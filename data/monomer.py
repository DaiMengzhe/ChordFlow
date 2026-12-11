"""Single-chain sampling and fixed-backbone sequence design."""
import math
from pathlib import Path

import numpy as np
import torch

from data.common import protein, residue_constants as rc, so3_utils
from data.common.rigid_utils import Rigid
from data.common.utils import NM_TO_ANG_SCALE
from data.flow_matcher import atom37_from_trans_rots, centered_gaussian, uniform_so3


def read_backbone(path, device):
    """Extract residue frames without passing native identities to the model."""
    prot = protein.from_pdb_string(Path(path).read_text())
    if len(np.unique(prot.chain_index)) != 1:
        raise ValueError(f"Expected one protein chain in {path}")
    ids = [rc.atom_order[k] for k in ("N", "CA", "C")]
    if not prot.atom_mask[:, ids].all():
        raise ValueError(f"Every residue requires N, CA and C coordinates in {path}")
    xyz = torch.as_tensor(prot.atom_positions[:, ids], dtype=torch.float32, device=device)
    n, ca, c = xyz.unbind(dim=1)
    # The local x axis points from CA to C. N lies in the positive xy half-plane.
    frame = Rigid.from_3_points(2 * ca - c, ca, n)
    rot = frame.get_rots().get_rot_mats()
    if not torch.isfinite(xyz).all() or not (torch.linalg.det(rot) > 0.99).all():
        raise ValueError(f"Invalid backbone geometry in {path}")
    return (ca - ca.mean(dim=0))[None], rot[None]


def unmask(tokens, logits, t, dt, temperature, noise):
    """Reveal the most confident masked sites, then stochastically mask again."""
    probs = (logits[..., :20] / temperature).softmax(-1)
    masked = tokens == 20
    confidence = probs.amax(-1).masked_fill(~masked, -1)
    p = min(1.0, dt * (1 + noise * t) / (1 - t))
    count = torch.binomial(masked.sum(-1).float(), tokens.new_full((len(tokens),), p, dtype=torch.float))
    ranks = confidence.argsort(descending=True).argsort()
    samples = torch.multinomial(probs.flatten(0, 1), 1).view_as(tokens)
    updated = torch.where(ranks < count[:, None], samples, tokens)
    return updated.masked_fill(torch.rand_like(confidence) < dt * noise, 20)


@torch.inference_mode()
def sample_monomer(model, flow_cfg, length, device, *, backbone=None, temperature=0.1, noise=20.0):
    """Sample one chain, keeping memory independent of the number of designs."""
    if not math.isfinite(temperature) or temperature <= 0 or not math.isfinite(noise) or noise < 0:
        raise ValueError("Expected positive temperature and nonnegative noise")
    if not 0 < flow_cfg.min_t < 1 or flow_cfg.sampling.num_timesteps < 2:
        raise ValueError("Expected 0 < min_t < 1 and at least two time points")
    inverse = backbone is not None
    if inverse:
        trans, rots = backbone
        length = trans.size(1)
    else:
        if not isinstance(length, int) or length < 1:
            raise ValueError("monomer_len must be a positive integer")
        trans = centered_gaussian(1, length, device) * NM_TO_ANG_SCALE
        rots = uniform_so3(1, length, device)

    mask = torch.ones(1, length, device=device)
    batch = dict(
        res_mask=mask, fixed_mask=mask, chain_idx=mask.long(),
        residue_idx=torch.arange(length, device=device)[None],
        trans_sc=torch.zeros_like(trans), aatypes_sc=trans.new_zeros(1, length, 21),
        aatypes_t=torch.full((1, length), 20, dtype=torch.long, device=device),
        freeze_backbone=inverse,
    )
    times = torch.linspace(flow_cfg.min_t, 1.0, flow_cfg.sampling.num_timesteps).tolist()
    for i, t in enumerate(times):
        structure_time = trans.new_full((1, 1), 1.0 if inverse else t)
        batch.update(trans_t=trans, rotmats_t=rots, r3_t=structure_time, so3_t=structure_time,
                     cat_t=trans.new_full((1, 1), t))
        out = model(batch)
        logits = out["pred_logits"]
        endpoint = trans if inverse else out["pred_trans"]
        target_rot = rots if inverse else out["pred_rotmats"]
        if i == len(times) - 1:
            if not all(torch.isfinite(x).all() for x in (endpoint, target_rot, logits)):
                raise FloatingPointError("Non-finite monomer prediction")
            return endpoint, target_rot, logits[..., :20].argmax(-1)
        dt = times[i + 1] - t
        if flow_cfg.is_self_condition:
            batch.update(trans_sc=endpoint, aatypes_sc=logits)
        if not inverse:
            trans = trans + (endpoint - trans) * (dt / (1 - t))
            if flow_cfg.rots.sample_schedule == "exp":
                scale = flow_cfg.rots.exp_rate
            elif flow_cfg.rots.sample_schedule == "linear":
                scale = 1 / (1 - t)
            else:
                raise ValueError(f"Unknown rotation schedule {flow_cfg.rots.sample_schedule}")
            rots = so3_utils.geodesic_t(dt * scale, target_rot, rots)
        batch["aatypes_t"] = unmask(batch["aatypes_t"], logits, t, dt, temperature, noise)


def write_sample(directory, name, prediction, input_pdb=None):
    trans, rots, tokens = prediction
    aa = tokens[0].cpu().numpy()
    sequence = "".join(rc.restypes[i] for i in aa)
    fasta = directory / f"{name}.fasta"
    fasta.write_text(f">{name}\n{sequence}\n")
    record = dict(name=name, length=len(aa), sequence=sequence, fasta_path=str(fasta))
    if input_pdb is not None:
        record["input_pdb"] = str(input_pdb)
    else:
        xyz = atom37_from_trans_rots(rots, trans)[0].cpu().numpy()
        mask = np.zeros(xyz.shape[:2])
        mask[:, [rc.atom_order[k] for k in ("N", "CA", "C", "O")]] = 1
        if not np.isfinite(xyz).all():
            raise FloatingPointError("Non-finite atom coordinates")
        prot = protein.Protein(xyz, aa, mask, np.arange(1, len(aa) + 1),
                               np.zeros(len(aa), dtype=int), np.zeros_like(mask))
        pdb = directory / f"{name}.pdb"
        pdb.write_text(protein.to_pdb(prot))
        record["pdb_path"] = str(pdb)
    return record
