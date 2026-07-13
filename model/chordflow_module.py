import os
import shutil
import time
import json
import yaml
import glob
import re
import logging
import random
import subprocess
import traceback
import uuid
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import pytorch_lightning as pl
from pytorch_lightning.loggers.wandb import WandbLogger

# BioPython
from Bio.PDB import (
    PDBParser, MMCIFParser, Superimposer,
    PDBIO, Structure, Model, Chain, Residue, Atom
)
from Bio.SeqUtils import seq1



from pdbfixer import PDBFixer
from openmm.app import PDBFile, PDBxFile
import wandb
from data.atom2pdb import atom37_to_pdb
from data.common import residue_constants, so3_utils
from data.flow_matcher import FlowMatcher
from model.chordflow import ChordFlow

# -----------------------------------------------------------------------------
# Configuration & Constants
# -----------------------------------------------------------------------------
PROTEINMPNN_DIR = os.environ.get("PROTEINMPNN_DIR")
MICROMAMBA_EXE = os.environ.get("MICROMAMBA_EXE") or shutil.which("micromamba")
OPENFOLD3_EXE = os.environ.get("OPENFOLD3_EXE", "run_openfold")
CUDA_HOME = os.environ.get("CUDA_HOME", "/usr/local/cuda")

# Environment Names
ENV_BOLTZ2 = "bffold"
ENV_OPENFOLD3 = "bffold3"

# Chain IDs
RECEPTOR_CHAIN = "A"
BINDER_CHAIN = "B"

CKPT_KEY_RENAMES = (
    ("binder_flow.", "chord_flow."),
    ("binder_model.", "chordflow_model."),
    ("chord_flow.binder_model.", "chord_flow.chordflow_model."),
    ("binder_flow.binder_model.", "chord_flow.chordflow_model."),
    ("linear_q_vec", "linear_q_direction"),
    ("linear_k_vec", "linear_k_direction"),
    ("linear_vfn_q_pts", "linear_geo_query_points"),
    ("linear_vfn_v_pts", "linear_geo_value_points"),
    ("vfn_vlinear", "geo_point_mixer"),
    (".gbf.", ".radial_basis."),
    (".radial_basis.anchor_means", ".radial_basis.kernel_means"),
    (".radial_basis.anchor_var", ".radial_basis.kernel_scales"),
    (".radial_basis.Linear.", ".radial_basis.proj."),
    (".geo_point_mixer.Linear.", ".geo_point_mixer.proj."),
    ("vec_pool", "direction_pool"),
)


def remap_checkpoint_key(key: str) -> str:
    new_key = key
    for old, new in CKPT_KEY_RENAMES:
        new_key = new_key.replace(old, new)
    return new_key


def remap_state_dict_keys(state_dict: dict) -> dict:
    if not state_dict:
        return state_dict
    remapped = state_dict.__class__()
    for key, value in state_dict.items():
        remapped[remap_checkpoint_key(key)] = value
    return remapped

# -----------------------------------------------------------------------------
# Utility Functions (System & File I/O)
# -----------------------------------------------------------------------------

def remove_cache():
    """Cleans up temporary OpenFold cache files."""
    try:
        cache_files = glob.glob('/tmp/of3_*')
        for path in cache_files:
            # print(f"Cleaning cache: {path}") # Reduce verbosity unless needed
            if os.path.isdir(path):
                shutil.rmtree(path)
            else:
                os.remove(path)
    except Exception as e:
        print(f"Warning: Failed to clean cache: {e}")

def run_command(command, cwd=".", env_name=None):
    """Executes a shell command, optionally inside a conda environment."""
    if env_name:
        if not MICROMAMBA_EXE:
            raise RuntimeError(
                "MICROMAMBA_EXE is not configured and micromamba is not available in PATH."
            )
        if isinstance(command, list):
            cmd_str = " ".join(command)
        else:
            cmd_str = command
        full_command = f"{MICROMAMBA_EXE} run -n {env_name} {cmd_str}"
    else:
        full_command = command

    try:
        subprocess.run(
            full_command, shell=True, check=True, capture_output=False, text=True, cwd=cwd
        )
    except subprocess.CalledProcessError as e:
        print(f"FATAL: Command failed: {full_command}")
        print(f"STDERR: {e.stderr}")
        raise e

def t_stratified_loss(batch_t, batch_loss, num_bins=4, loss_name='loss'):
    """Stratifies loss by time t bins for logging."""
    to_numpy = lambda x: x.detach().cpu().numpy()

    batch_t = to_numpy(batch_t)
    batch_loss = to_numpy(batch_loss)
    flat_losses = batch_loss.flatten()
    flat_t = batch_t.flatten()

    bin_edges = np.linspace(0.0, 1.0 + 1e-3, num_bins + 1)
    bin_idx = np.sum(bin_edges[:, None] <= flat_t[None, :], axis=0) - 1

    t_binned_loss = np.bincount(bin_idx, weights=flat_losses)
    t_binned_n = np.bincount(bin_idx)

    stratified_losses = {}
    for t_bin in np.unique(bin_idx).tolist():
        if t_binned_n[t_bin] > 0:
            bin_start = bin_edges[t_bin]
            bin_end = bin_edges[t_bin + 1]
            t_range = f'{loss_name} t=[{bin_start:.2f},{bin_end:.2f})'
            range_loss = t_binned_loss[t_bin] / t_binned_n[t_bin]
            stratified_losses[t_range] = range_loss

    return stratified_losses

# -----------------------------------------------------------------------------
# PDB & Structure Utils
# -----------------------------------------------------------------------------

def get_sequences_from_pdb(pdb_file, chain_ids):
    parser = PDBParser(QUIET=True)
    try:
        structure = parser.get_structure("s", pdb_file)
    except Exception as e:
        print(f"Error parsing PDB {pdb_file}: {e}")
        return {}

    sequences = {}
    for chain in structure[0]:
        if chain.id in chain_ids:
            try:
                # 只提取标准残基 (id[0] == ' ')
                seq = "".join(seq1(residue.get_resname()) for residue in chain if residue.id[0] == ' ')
                sequences[chain.id] = seq
            except KeyError:
                pass
    return sequences

def calculate_binder_rmsd(ref_pdb, pred_pdb, receptor_chain_id, binder_chain_id):
    """
    Calculates RMSD for the binder chain after superimposing the receptor chain.
    """
    def load_structure(path):
        try:
            return PDBParser(QUIET=True).get_structure("s", path)
        except Exception:
            try:
                return MMCIFParser(QUIET=True).get_structure("s", path)
            except Exception as e:
                logging.warning(f"Failed to parse {path}: {e}")
                return None

    ref_struct = load_structure(ref_pdb)
    pred_struct = load_structure(pred_pdb)
    if ref_struct is None or pred_struct is None:
        return 999.9

    def get_ca_atoms(struct, chain_id):
        try:
            chain = struct[0][chain_id]
        except KeyError:
            logging.warning(f"Chain {chain_id} not found in structure.")
            return []
        return [a for a in chain.get_atoms() if a.get_id() == "CA"]

    ref_r_ca = get_ca_atoms(ref_struct, receptor_chain_id)
    pred_r_ca = get_ca_atoms(pred_struct, receptor_chain_id)
    ref_b_ca = get_ca_atoms(ref_struct, binder_chain_id)
    pred_b_ca = get_ca_atoms(pred_struct, binder_chain_id)

    # Check validity
    if not (ref_r_ca and pred_r_ca and ref_b_ca and pred_b_ca):
        return 999.9
    if len(ref_r_ca) != len(pred_r_ca) or len(ref_b_ca) != len(pred_b_ca):
        return 999.9

    # Superimpose Receptor
    sup = Superimposer()
    sup.set_atoms(ref_r_ca, pred_r_ca)
    sup.apply(list(pred_struct.get_atoms()))

    # Calculate Binder CA RMSD
    ref_coords = np.vstack([a.get_coord() for a in ref_b_ca])
    pred_coords = np.vstack([a.get_coord() for a in pred_b_ca])
    diff = ref_coords - pred_coords
    total_sq = np.sum(np.square(diff))
    rmsd = np.sqrt(total_sq / len(ref_b_ca))
    return float(rmsd)

def load_openfold_cif_fixed(filepath, output_file, structure_id="OpenFold"):
    """Converts OpenFold CIF output to a simplified PDB format."""
    structure = Structure.Structure(structure_id)
    model = Model.Model(0)
    structure.add(model)
    chains = {}
    residues = {}
    atom_serial = 1

    with open(filepath, 'r') as f:
        for line in f:
            if not line.startswith("ATOM"): continue
            parts = line.split()
            try:
                # Basic parsing based on column approximation (MMCIF style from OpenFold)
                atom_name = parts[2]
                element = parts[1]
                res_name = parts[4]
                chain_id = parts[5]
                res_seq = int(parts[9])
                plddt = float(parts[13])
                x, y, z = float(parts[15]), float(parts[16]), float(parts[17])

                if chain_id not in chains:
                    chain = Chain.Chain(chain_id)
                    model.add(chain)
                    chains[chain_id] = chain
                else:
                    chain = chains[chain_id]

                res_key = (chain_id, res_seq)
                if res_key not in residues:
                    residue = Residue.Residue((' ', res_seq, ' '), res_name, '')
                    chain.add(residue)
                    residues[res_key] = residue
                else:
                    residue = residues[res_key]

                if residue.has_id(atom_name): continue

                coord = np.array([x, y, z], dtype="f")
                fullname = f"{atom_name:<4}" if len(atom_name) >= 4 else f" {atom_name:<3}"

                atom = Atom.Atom(
                    name=atom_name, coord=coord, bfactor=plddt, occupancy=1.00,
                    altloc=' ', fullname=fullname, serial_number=atom_serial, element=element
                )
                residue.add(atom)
                atom_serial += 1
            except (IndexError, ValueError):
                continue

    io = PDBIO()
    io.set_structure(structure)
    io.save(output_file)
    return output_file

def get_boltz_scores(score_file):
    try:
        with open(score_file, 'r') as f:
            data = json.load(f)
        return {
            'plddt': data.get('avg_plddt', 0.0),
            'iptm': data.get('iptm', 0.0),
            'ptm': data.get('ptm', 0.0)
        }
    except Exception:
        return {'plddt': 0.0, 'iptm': 0.0, 'ptm': 0.0}

# -----------------------------------------------------------------------------
# External Tools Wrappers (ProteinMPNN, Boltz, OpenFold)
# -----------------------------------------------------------------------------

def find_best_mpnn_sequence(output_text: str) -> Optional[str]:
    lines = output_text.strip().split('\n')
    designed_sequences = []
    for i in range(len(lines) - 1):
        header = lines[i]
        if header.startswith('>T='):
            sequence = lines[i + 1]
            score_match = re.search(r"score=([\d\.]+)", header)
            if score_match:
                designed_sequences.append({'score': float(score_match.group(1)), 'sequence': sequence})

    if not designed_sequences:
        return None
    best = min(designed_sequences, key=lambda x: x['score'])
    return best['sequence']

def run_proteinmpnn_for_full_binder(pdb_file, receptor_chain, binder_chain, work_dir):
    """Executes ProteinMPNN to redesign the binder sequence."""
    if not PROTEINMPNN_DIR:
        raise RuntimeError("Set PROTEINMPNN_DIR before enabling external validation.")
    mpnn_work_dir = os.path.join(work_dir, "mpnn_run")
    os.makedirs(mpnn_work_dir, exist_ok=True)

    parsed_pdb_path = os.path.join(mpnn_work_dir, "parsed_pdbs.json")
    pdb_dir_for_parsing = os.path.join(mpnn_work_dir, "input_pdbs")
    os.makedirs(pdb_dir_for_parsing, exist_ok=True)
    shutil.copy(pdb_file, pdb_dir_for_parsing)

    # 1. Parse PDB
    parse_script = os.path.join(PROTEINMPNN_DIR, "helper_scripts/parse_multiple_chains.py")
    run_command(f"python {parse_script} --input_path {pdb_dir_for_parsing} --output_path {parsed_pdb_path}")

    # 2. Assign Fixed Chains
    fixed_chain_path = os.path.join(mpnn_work_dir, "fixed_chain.json")
    fixed_chain_script = os.path.join(PROTEINMPNN_DIR, "helper_scripts/assign_fixed_chains.py")
    run_command(f"python {fixed_chain_script} --input_path {parsed_pdb_path} "
                f"--output_path {fixed_chain_path} --chain_list {binder_chain}")

    # 3. Run MPNN
    output_path = os.path.join(mpnn_work_dir, "output")
    if os.path.exists(output_path): shutil.rmtree(output_path)
    os.makedirs(output_path)

    run_script = os.path.join(PROTEINMPNN_DIR, "protein_mpnn_run.py")
    mpnn_cmd = (f"python {run_script} --jsonl_path {parsed_pdb_path} "
                f"--chain_id_jsonl {fixed_chain_path} "
                f"--out_folder {output_path} --num_seq_per_target 2 "
                f"--sampling_temp \"0.1\" --batch_size 1")
    run_command(mpnn_cmd)

    # 4. Read Results
    pdb_name = os.path.splitext(os.path.basename(pdb_file))[0]
    output_fasta = os.path.join(output_path, "seqs", f"{pdb_name}.fa")

    if os.path.exists(output_fasta):
        with open(output_fasta, 'r') as f:
            return find_best_mpnn_sequence(f.read())
    return None

def run_boltz_predict(sequences, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    yaml_file = os.path.join(output_dir, "multimer.yaml")

    data_to_write = {
        'version': 1,
        'sequences': [{'protein': {'id': chain_id, 'sequence': seq}} for chain_id, seq in sequences.items()]
    }
    with open(yaml_file, "w") as f:
        yaml.dump(data_to_write, f, sort_keys=False)

    cmd = f"boltz predict {yaml_file} --override --use_msa_server --use_potentials --output_format pdb --out_dir {output_dir}"
    run_command(cmd, env_name=ENV_BOLTZ2)

    pred_pdb_path = os.path.join(output_dir, "boltz_results_multimer/predictions/multimer/multimer_model_0.pdb")
    scores_file_path = os.path.join(output_dir, "boltz_results_multimer/predictions/multimer/confidence_multimer_model_0.json")

    return pred_pdb_path, scores_file_path

def run_openfold3_predict(sequences, output_dir, job_name="sample"):
    os.makedirs(output_dir, exist_ok=True)
    abs_output_dir = os.path.abspath(output_dir)
    json_path = os.path.join(abs_output_dir, f"{job_name}.json")
    CUDA_BIN = os.path.join(CUDA_HOME, "bin")

    # Construct JSON
    chain_entries = [
        {"molecule_type": "protein", "chain_ids": [cid], "sequence": seq}
        for cid, seq in sequences.items()
    ]
    data_to_write = {"queries": {job_name: {"chains": chain_entries}}}

    with open(json_path, "w") as f:
        json.dump(data_to_write, f, indent=4)

    # Run OpenFold3
    cmd = (
        f"export PATH={CUDA_BIN}:$PATH && "
        f"export CUDA_HOME={CUDA_HOME} && "
        f"{OPENFOLD3_EXE} predict "
        f"--query_json={json_path} "
        f"--output_dir={abs_output_dir} "
    )
    print(f"Running OpenFold3: {cmd}")

    try:
        run_command(cmd, env_name=None)
    except Exception as e:
        print(f"OpenFold3 execution failed: {e}")
        return None, None

    # Locate results
    prediction_dir = os.path.join(abs_output_dir, job_name)
    seed_dir = os.path.join(prediction_dir, 'seed_42')
    if os.path.exists(seed_dir):
        prediction_dir = seed_dir

    pred_struct_path = None
    scores_path = None

    if os.path.exists(prediction_dir):
        # Find Structure
        for f in os.listdir(prediction_dir):
            if (f.endswith(".cif") or f.endswith(".pdb")) and "1_model" in f:
                full_path = os.path.join(prediction_dir, f)
                if f.endswith(".cif"):
                    # Convert CIF to PDB for consistency
                    fixed_pdb_path = full_path.replace(".cif", "_fixed.pdb")
                    pred_struct_path = load_openfold_cif_fixed(full_path, fixed_pdb_path)
                    break
                else:
                    pred_struct_path = full_path
                    break

        # Find Scores
        for f in os.listdir(prediction_dir):
            if f.endswith(".json") and ("1_confidences_aggregated" in f or "summary" in f):
                scores_path = os.path.join(prediction_dir, f)
                break

    if not pred_struct_path:
        print(f"Warning: No structure found in {prediction_dir}.")

    return pred_struct_path, scores_path

# -----------------------------------------------------------------------------
# PyTorch Lightning Module
# -----------------------------------------------------------------------------

class ChordFlowModule(pl.LightningModule):
    def __init__(self, cfg, freeze_recovery_head=False):
        super().__init__()
        self.cfg = cfg
        self.model_cfg = cfg.model
        self.train_cfg = cfg.Training
        self.flowmatcher_cfg = cfg.flowmatcher

        self.chord_flow = ChordFlow(cfg.model)
        self.flowmatcher = FlowMatcher(cfg.flowmatcher)

        self.validation_epoch_samples = []
        self.validation_epoch_metrics = []

        self.save_hyperparameters()
        self._checkpoint_dir = None
        self._inference_dir = None
        self.epoch_start_time = 0

        self.aatype_tokens = cfg.model.aatype_tokens
        if freeze_recovery_head:
            self.freeze_aatypes_recovery_head()

    @staticmethod
    def remap_state_dict_keys(state_dict: dict) -> dict:
        return remap_state_dict_keys(state_dict)

    @classmethod
    def load_weights_from_checkpoint(cls, checkpoint_path, cfg, map_location="cpu"):
        """Build a module from a full Lightning checkpoint or a weights-only state dict."""
        try:
            checkpoint = torch.load(
                checkpoint_path,
                map_location=map_location,
                weights_only=True,
                mmap=True,
            )
        except TypeError:
            checkpoint = torch.load(checkpoint_path, map_location=map_location)
        except Exception:
            # Legacy Lightning checkpoints may contain config objects blocked by weights_only.
            checkpoint = torch.load(
                checkpoint_path,
                map_location=map_location,
                weights_only=False,
                mmap=True,
            )

        if not isinstance(checkpoint, dict):
            raise TypeError(f"Unsupported checkpoint format: {type(checkpoint).__name__}")

        if isinstance(checkpoint.get("ema_weights"), dict):
            state_dict = checkpoint["ema_weights"]
        elif isinstance(checkpoint.get("state_dict"), dict):
            state_dict = checkpoint["state_dict"]
        elif checkpoint and all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
            state_dict = checkpoint
        else:
            raise ValueError(
                "Checkpoint does not contain ema_weights, state_dict, or a weights-only tensor map."
            )

        module = cls(cfg)
        module.load_state_dict(remap_state_dict_keys(state_dict), strict=True)
        return module

    def on_load_checkpoint(self, checkpoint):
        if "state_dict" in checkpoint:
            checkpoint["state_dict"] = remap_state_dict_keys(checkpoint["state_dict"])
        if "ema_weights" in checkpoint:
            checkpoint["ema_weights"] = remap_state_dict_keys(checkpoint["ema_weights"])

    # --- Properties ---

    @property
    def checkpoint_dir(self):
        if self._checkpoint_dir is None:
            dir_path = self.train_cfg.checkpointer.dirpath
            if dist.is_initialized():
                container = [dir_path if dist.get_rank() == 0 else None]
                dist.broadcast_object_list(container, src=0)
                dir_path = container[0]

            self._checkpoint_dir = dir_path
            if self._checkpoint_dir and (not dist.is_initialized() or dist.get_rank() == 0):
                os.makedirs(self._checkpoint_dir, exist_ok=True)
        return self._checkpoint_dir

    @property
    def inference_dir(self):
        if self._inference_dir is None:
            dir_path = self.train_cfg.inference_dir
            if dist.is_initialized():
                container = [dir_path if dist.get_rank() == 0 else None]
                dist.broadcast_object_list(container, src=0)
                dir_path = container[0]

            self._inference_dir = dir_path
            if self._inference_dir and (not dist.is_initialized() or dist.get_rank() == 0):
                os.makedirs(self._inference_dir, exist_ok=True)
        return self._inference_dir

    # --- Setup & Helpers ---

    def freeze_aatypes_recovery_head(self):
        print("Attempting to freeze 'aatypes_recovery' head...")
        try:
            head_to_freeze = self.chord_flow.chordflow_model.aatypes_recovery
            for param in head_to_freeze.parameters():
                param.requires_grad = False
            head_to_freeze.eval()
            print("'aatypes_recovery' head has been successfully frozen.")
        except AttributeError:
            print("ERROR: Could not find 'self.chord_flow.chordflow_model.aatypes_recovery'.")

    def configure_optimizers(self):
        trainable_params = filter(lambda p: p.requires_grad, self.chord_flow.parameters())
        return torch.optim.AdamW(params=trainable_params, **self.train_cfg.optimizer)

    def _log_scalar(self, key, value, **kwargs):
        # Default settings for cleaner logging calls
        kwargs.setdefault('on_step', True)
        kwargs.setdefault('on_epoch', False)
        kwargs.setdefault('prog_bar', True)
        self.log(key, value, **kwargs)

    # --- Training Loop ---

    def on_train_start(self) -> None:
        self.epoch_start_time = time.time()

    def on_train_epoch_end(self) -> None:
        epoch_time = (time.time() - self.epoch_start_time) / 60
        self.log("train/epoch_time", epoch_time, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.epoch_start_time = time.time()

    def model_step(self, noisy_batch):
        training_cfg = self.train_cfg
        loss_mask = noisy_batch['res_mask'] * noisy_batch['fixed_mask']
        loss_deno = torch.sum(loss_mask, dim=-1) * 3

        if torch.any(torch.sum(loss_mask, dim=-1) < 1):
            raise ValueError("Noisy batch has no valid residues")

        # Ground Truth
        gt_trans_1 = noisy_batch['trans_1']
        gt_rotmats_1 = noisy_batch['rotmats_1']
        gt_aatypes_1 = torch.clamp(noisy_batch['aatypes_1'], min=0, max=19)

        # Time & Scaling
        rotmats_t = noisy_batch['rotmats_t']
        r3_t = noisy_batch['r3_t']
        so3_t = noisy_batch['so3_t']

        r3_norm_scale = 1 - torch.min(r3_t[..., None], torch.tensor(training_cfg.t_normalize_clip))
        so3_norm_scale = 1 - torch.min(so3_t[..., None], torch.tensor(training_cfg.t_normalize_clip))
        cat_norm_scale = 1.0

        # Model Forward
        model_out = self.chord_flow(noisy_batch)
        pred_trans_1 = model_out['pred_trans']
        pred_rotmats_1 = model_out['pred_rotmats']
        pred_logits_1 = model_out['pred_logits']

        # --- Loss Calculation ---

        # 1. AA Type Loss
        # Mask predictions: Keep prediction where mask is True, otherwise use GT to avoid loss
        pred_logits_1 = torch.where(loss_mask.bool()[..., None], pred_logits_1,
                                    torch.nn.functional.one_hot(gt_aatypes_1.long(), num_classes=21).float())

        ce_loss = torch.nn.functional.cross_entropy(
            pred_logits_1.reshape(-1, self.aatype_tokens)[..., :20],
            gt_aatypes_1.flatten().long(),
            reduction='none',
        ).reshape(loss_mask.shape) / cat_norm_scale

        aatype_loss = torch.sum(ce_loss * loss_mask, dim=-1) / (loss_deno / 3)
        aatype_loss *= training_cfg.aatype_loss_weight

        # 2. Translation VF Loss
        trans_diff = (gt_trans_1 - pred_trans_1) / r3_norm_scale * training_cfg.trans_scale
        trans_loss = training_cfg.trans_loss_weight * torch.sum(
            trans_diff ** 2 * loss_mask[..., None], dim=(-1, -2)
        ) / loss_deno

        # 3. Rotation VF Loss
        gt_rot_vf = so3_utils.calc_rot_vf(rotmats_t.float(), gt_rotmats_1.float())
        pred_rots_vf = so3_utils.calc_rot_vf(rotmats_t.float(), pred_rotmats_1.float())

        rots_vf_diff = (gt_rot_vf - pred_rots_vf) / so3_norm_scale
        rots_vf_loss = training_cfg.rot_vf_loss_weight * torch.sum(
            rots_vf_diff ** 2 * loss_mask[..., None], dim=(-1, -2)
        ) / loss_deno

        # Total Loss
        train_loss = trans_loss + rots_vf_loss + aatype_loss

        # Safety Check
        if torch.any(torch.isnan(train_loss)):
            raise ValueError('train_loss NaN encountered')

        return {
            "trans_loss": trans_loss,
            "aatype_loss": aatype_loss,
            "rots_vf_loss": rots_vf_loss,
            "train_loss": train_loss,
        }

    def training_step(self, batch, batch_idx):
        self.flowmatcher.set_device(batch['res_mask'].device)
        noisy_batch = self.flowmatcher.sample_batch(batch)

        # Self-Conditioning Logic
        if self.flowmatcher_cfg.is_self_condition and random.random() > 0.5:
            with torch.no_grad():
                try:
                    model_sc_out = self.chord_flow(noisy_batch)
                    noisy_batch['trans_sc'] = (
                            model_sc_out['pred_trans'] * noisy_batch['fixed_mask'][..., None]
                            + noisy_batch['trans_1'] * (1 - noisy_batch['fixed_mask'][..., None])
                    )
                    logits_1 = torch.nn.functional.one_hot(batch['aatypes_1'].long(), num_classes=21).float()
                    noisy_batch['aatypes_sc'] = (
                            model_sc_out['pred_logits'] * noisy_batch['fixed_mask'][..., None]
                            + logits_1 * (1 - noisy_batch['fixed_mask'][..., None])
                    )
                except Exception as e:
                    print(f"Skipping SC batch due to error: {e}")
                    return torch.tensor(0.0, requires_grad=True, device=batch['res_mask'].device)

        try:
            batch_losses = self.model_step(noisy_batch)
        except Exception as e:
            print(f"Skipping training step due to error: {e}")
            return torch.tensor(0.0, requires_grad=True, device=batch['res_mask'].device)

        # Logging
        batch_size = noisy_batch['res_mask'].shape[0]
        total_losses = {k: torch.mean(v) for k, v in batch_losses.items()}

        self._log_scalar('train_loss', total_losses['train_loss'], on_step=True, on_epoch=True, batch_size=batch_size)
        for k, v in total_losses.items():
            if k != 'train_loss':
                self._log_scalar(f"train/{k}", v, batch_size=batch_size)

        # Stratified Losses
        so3_t = torch.squeeze(noisy_batch['so3_t'])
        r3_t = torch.squeeze(noisy_batch['r3_t'])
        cat_t = torch.squeeze(noisy_batch['cat_t'])

        self._log_scalar("train/so3_t", torch.mean(so3_t), batch_size=batch_size)

        for loss_name, loss_dict in batch_losses.items():
            if loss_name == 'train_loss': continue

            curr_t = so3_t if loss_name == 'rots_vf_loss' else (cat_t if loss_name == 'aatype_loss' else r3_t)
            stratified = t_stratified_loss(curr_t, loss_dict, loss_name=loss_name)

            for k, v in stratified.items():
                self._log_scalar(f"train/{k}", v, prog_bar=False, batch_size=batch_size)

        self._log_scalar("train/length", batch['res_mask'].shape[1], batch_size=batch_size)

        return total_losses['train_loss']

    # --- Validation Loop ---

    def validation_step(self, receptor_batch, batch_idx):
        res_mask = receptor_batch['res_mask']
        self.flowmatcher.set_device(res_mask.device)
        self.sample_write_dir = self.flowmatcher_cfg.sample_write_dir

        batch_size = res_mask.shape[0]
        basename = receptor_batch['path_basename'][0].split('_')[0]
        res_num = receptor_batch['length_binder'][0].long().cpu().item()

        # Inference
        prot_traj, _, aatypes_traj = self.flowmatcher.inference_sample(
            num_res=receptor_batch['length_binder'],
            receptor_len=receptor_batch['length_receptor'],
            model=self.chord_flow,
            fixed_mask=receptor_batch['fixed_mask'],
            trans_1=receptor_batch['trans_1'],
            rotmats_1=receptor_batch['rotmats_1'],
            aatypes_1=receptor_batch['aatypes_1'],
            residue_idx=None, chain_idx=None,
            esm_embedding=receptor_batch['esm2_embedding'],
            hotspots=receptor_batch['hotspots'],
            ss_type=receptor_batch['ss_type'],
        )

        atom37_pos = prot_traj[-1].cpu().numpy()
        aatypes_1 = aatypes_traj[-1].cpu().numpy().astype(int)

        receptor_len_int = receptor_batch['length_receptor'].squeeze(0).cpu().int().item()
        chain_idx = np.ones_like(receptor_batch['fixed_mask'].cpu().numpy())
        chain_idx[:, :receptor_len_int] = 0

        # Process each sample in batch
        for i in range(batch_size):
            sample_dir = os.path.join(
                self.sample_write_dir,
                f'sample_{basename}_idx_{batch_idx}_len_{res_num}_prot'
            )
            os.makedirs(sample_dir, exist_ok=True)

            raw_pdb_path = os.path.join(sample_dir, 'sample.pdb')

            # Save PDB
            atom37_to_pdb(
                save_to=raw_pdb_path,
                atom_positions=atom37_pos[i],
                aatype=aatypes_1[i],
                chain_index=chain_idx,
                no_indexing=True
            )

            # PDBFixer
            if self.flowmatcher_cfg.fix:
                try:
                    fixer = PDBFixer(filename=raw_pdb_path)
                    fixer.removeHeterogens()
                    fixer.findNonstandardResidues()
                    fixer.replaceNonstandardResidues()
                    fixer.findMissingResidues()
                    fixer.findMissingAtoms()
                    fixer.addMissingAtoms(seed=42)
                    PDBFile.writeFile(fixer.topology, fixer.positions, open(raw_pdb_path, 'w'), keepIds=True)
                except Exception as e:
                    print(f"PDBFixer failed: {e}")

            # Log to WandB
            if isinstance(self.logger, WandbLogger):
                self.validation_epoch_samples.append(
                    [raw_pdb_path, self.global_step, wandb.Molecule(raw_pdb_path)]
                )

            external_validation = self.train_cfg.get("external_validation", {})
            if not external_validation.get("enabled", False):
                continue

            # --- External Validation (MPNN & OpenFold) ---
            designable_metrics = {'proteinmpnn_rmsd': 999.9, 'proteinmpnn_plddt': 0.0, 'proteinmpnn_iptm': 0.0}
            orig_metrics = {'orig_rmsd': 999.9, 'orig_plddt': 0.0, 'orig_iptm': 0.0}

            try:
                # 1. ProteinMPNN Design
                print(f"Running ProteinMPNN on {raw_pdb_path}...")
                new_binder_seq = run_proteinmpnn_for_full_binder(raw_pdb_path, RECEPTOR_CHAIN, BINDER_CHAIN, sample_dir)

                if new_binder_seq:
                    # 2. Prepare Sequences
                    seqs_from_pdb = get_sequences_from_pdb(raw_pdb_path, [RECEPTOR_CHAIN, BINDER_CHAIN])
                    if RECEPTOR_CHAIN in seqs_from_pdb:
                        orig_input_seqs = {RECEPTOR_CHAIN: seqs_from_pdb[RECEPTOR_CHAIN], BINDER_CHAIN: seqs_from_pdb[BINDER_CHAIN]}
                        mpnn_input_seqs = {RECEPTOR_CHAIN: seqs_from_pdb[RECEPTOR_CHAIN], BINDER_CHAIN: new_binder_seq}

                        boltz_out_dir = os.path.join(sample_dir, "boltz_prediction")

                        # 3. Run OpenFold3 on Original & Designed
                        remove_cache()
                        # Retry logic implicitly handled by calling it once cleanly, or wrapped loop if needed
                        orig_pdb, orig_scores_path = run_openfold3_predict(orig_input_seqs, boltz_out_dir, job_name="orig")

                        remove_cache()
                        mpnn_pdb, mpnn_scores_path = run_openfold3_predict(mpnn_input_seqs, boltz_out_dir, job_name="mpnn")

                        # 4. Calculate Metrics
                        if orig_pdb and os.path.exists(orig_pdb):
                            orig_rmsd = calculate_binder_rmsd(raw_pdb_path, orig_pdb, RECEPTOR_CHAIN, BINDER_CHAIN)
                            orig_sc = get_boltz_scores(orig_scores_path)
                            orig_metrics = {
                                'orig_rmsd': orig_rmsd, 'orig_plddt': orig_sc['plddt'], 'orig_iptm': orig_sc['iptm']
                            }

                        if mpnn_pdb and os.path.exists(mpnn_pdb):
                            mpnn_rmsd = calculate_binder_rmsd(raw_pdb_path, mpnn_pdb, RECEPTOR_CHAIN, BINDER_CHAIN)
                            mpnn_sc = get_boltz_scores(mpnn_scores_path)
                            designable_metrics = {
                                'proteinmpnn_rmsd': mpnn_rmsd, 'proteinmpnn_plddt': mpnn_sc['plddt'], 'proteinmpnn_iptm': mpnn_sc['iptm']
                            }
                else:
                    print("ProteinMPNN failed to return a sequence.")

            except Exception as e:
                print(f"Error during Validation Pipeline: {e}")
                traceback.print_exc()

            torch.cuda.empty_cache()

            # Aggregate metrics
            combined_metrics = {**designable_metrics, **orig_metrics}
            self.validation_epoch_metrics.append(pd.DataFrame([combined_metrics]))

    def on_validation_epoch_end(self):
        # Log Samples
        if self.validation_epoch_samples and isinstance(self.logger, WandbLogger):
            self.logger.log_table(
                key='valid/samples',
                columns=['prot_saved_path', 'step', 'Binder'],
                data=self.validation_epoch_samples
            )
            self.validation_epoch_samples.clear()

        # Log Metrics
        if self.validation_epoch_metrics:
            val_epoch_metrics = pd.concat(self.validation_epoch_metrics)
            for metric_name, metric_val in val_epoch_metrics.mean().to_dict().items():
                self._log_scalar(
                    f'valid/{metric_name}', metric_val, on_step=False, on_epoch=True, prog_bar=True
                )
            self.validation_epoch_metrics.clear()

    # --- Prediction Loop ---

    def predict_step(self, receptor_batch, batch_idx):
        self.flowmatcher.set_device(receptor_batch['res_mask'].device)
        self.inference_write_dir = self.flowmatcher_cfg.inference_write_dir

        fixed_mask = receptor_batch['fixed_mask'] # 0=Fixed(Receptor), 1=Flexible(Binder)

        input_trans = receptor_batch['trans_1']
        input_rotmats = receptor_batch['rotmats_1']
        input_aatypes = receptor_batch['aatypes_1']

        is_binder_design = False
        is_inverse_design = False
        is_forward_predict = False

        if not os.path.exists(self.inference_write_dir):
            os.makedirs(self.inference_write_dir)

        task = self.flowmatcher_cfg.task
        if task == 'binder_design':
            is_binder_design = True
        elif task == 'inverse_design':
            is_inverse_design = True
        elif task == 'forward_predict':
            is_forward_predict = True

        batch_size, num_res_all = fixed_mask.shape
        receptor_len = receptor_batch['length_receptor'][0].cpu().int().item()

        residue_idx = torch.arange(num_res_all)
        residue_idx[receptor_len:] += 200
        residue_idx = residue_idx[None].repeat(batch_size, 1).to(self.device)

        prot_traj, clean_traj, aatypes_traj, clean_aatypes_traj = self.flowmatcher.inference_sample(
            receptor_len=receptor_len,
            model=self.chord_flow,
            fixed_mask=fixed_mask,
            trans_1=input_trans,
            rotmats_1=input_rotmats,
            aatypes_1=input_aatypes,
            residue_idx=residue_idx,
            chain_idx=receptor_batch['chain_idx'],
            esm_embedding=receptor_batch['esm2_embedding'],
            hotspots=receptor_batch['hotspots'],
            ss_type=receptor_batch['ss_type'],
            # Flags
            forward_predict=is_forward_predict,
            inverse_design=is_inverse_design,
            binder_design=is_binder_design,
            separate_t=self.flowmatcher_cfg.separate_t,
        )

        atom37_pos = prot_traj[-1].cpu().numpy()
        aatypes_1 = aatypes_traj[-1].cpu().int().numpy()

        batch_size = receptor_batch['length_receptor'].size(0)

        # 预先定义氨基酸映射列表，避免在循环中重复定义
        # 假设 residue_constants.restypes 是标准20种氨基酸列表 ['A', 'R', ...]
        restypes = residue_constants.restypes

        # --- extra trajectory dump (independent loop) ---
        save_extra_traj = True
        extra_traj_dir = os.path.join(self.inference_write_dir, "_extra_traj")
        if save_extra_traj:
            os.makedirs(extra_traj_dir, exist_ok=True)




        def _to_aa_index(arr: np.ndarray) -> np.ndarray:
            # [T,B,N,21] -> [T,B,N], otherwise keep
            if arr.ndim == 4 and arr.shape[-1] == 21:
                arr = np.argmax(arr, axis=-1)
            return arr.astype(int)

        if save_extra_traj and task != 'inverse_design':
            prot_traj_np = _traj_to_numpy(prot_traj, "prot_traj", kind="pos")
            clean_traj_np = _traj_to_numpy(clean_traj, "clean_traj", kind="pos")
            aatypes_traj_np = _traj_to_numpy(aatypes_traj, "aatypes_traj", kind="aa")
            clean_aatypes_traj_np = _traj_to_numpy(clean_aatypes_traj, "clean_aatypes_traj", kind="aa")
            # print(prot_traj_np.shape)
            # print(clean_traj_np.shape)
            # print(aatypes_traj_np.shape)
            # print(clean_aatypes_traj_np.shape)

            for j in range(batch_size):
                unique_id = uuid.uuid4().hex[:8]
                base_name = f"{task}_{j}_{unique_id}"
                rec_len_j = int(receptor_batch['length_receptor'][j].cpu().item())
                binder_len_j = int(receptor_batch['length_binder'][j].cpu().item())
                n_j = rec_len_j + binder_len_j

                chain_idx_j = np.zeros(n_j, dtype=int)
                chain_idx_j[rec_len_j:] = 1  # A=0, B=1

                res_idx_j = np.zeros(n_j, dtype=int)
                res_idx_j[:rec_len_j] = np.arange(1, rec_len_j + 1)
                res_idx_j[rec_len_j:] = np.arange(1, binder_len_j + 1)

                # write_traj_pdb_with_aatype_traj(
                #     prot_pos_traj=prot_traj_np[:, j],
                #     file_path=os.path.join(extra_traj_dir, f"{base_name}_prot_traj.pdb"),
                #     aatype_traj=aatypes_traj_np[:, j],
                #     overwrite=True,
                #     no_indexing=True,
                #     chain_index=chain_idx_j,
                #     residue_index=res_idx_j
                # )
                # write_traj_pdb_with_aatype_traj(
                #     prot_pos_traj=clean_traj_np[:, j],
                #     file_path=os.path.join(extra_traj_dir, f"{base_name}_clean_traj.pdb"),
                #     aatype_traj=clean_aatypes_traj_np[:, j],
                #     overwrite=True,
                #     no_indexing=True,
                #     chain_index=chain_idx_j,
                #     residue_index=res_idx_j
                # )
        # 结束

        for i in range(batch_size):
            rec_len = int(receptor_batch['length_receptor'][i].cpu().int().item())
            binder_len = int(receptor_batch['length_binder'][i].cpu().int().item())

            # 确定任务前缀
            filename_prefix = 'binder_design'
            only_seq = False
            if task == 'inverse_design':
                filename_prefix = 'inverse_design'
                only_seq = True
            elif task == 'forward_predict':
                filename_prefix = 'forward_predict'

            # -----------------------------------------------------------
            # 优化点: 如果只需要序列 (Inverse Design), 直接处理并跳过 PDB 生成
            # -----------------------------------------------------------
            if only_seq:
                # 1. 切片: 只取 rec_len 之后的部分，即 Chain B (Binder)
                binder_aatypes = aatypes_1[i][rec_len:]

                # 2. 转换: 索引转单字母
                seq_chars = []
                for idx in binder_aatypes:
                    idx = int(idx)
                    if 0 <= idx < len(restypes):
                        seq_chars.append(restypes[idx])
                    else:
                        seq_chars.append('X') # 处理 unknown 或 gap
                sequence = ''.join(seq_chars)

                # 3. 保存: 使用标准的 FASTA 格式 (.fasta)
                seq_save_path = os.path.join(
                    self.inference_write_dir,
                    f'{filename_prefix}_{i}.fasta'
                )
                with open(seq_save_path, 'w') as seq_f:
                    # 写入 Header 和 Sequence
                    seq_f.write(f">{filename_prefix}_{i}_chainB\n")
                    seq_f.write(f"{sequence}\n")

                print(f"Saved Chain B sequence to {seq_save_path}")
                continue # 完成当前样本，跳过后续 PDB 处理

            # -----------------------------------------------------------
            # 如果需要保存 PDB (Binder Design / Forward Predict)
            # -----------------------------------------------------------

            # 构建 Chain/Residue Index
            chain_idx_i = np.zeros(rec_len + binder_len)
            chain_idx_i[rec_len:] = 1 # Binder设为Chain 1

            residue_idx_i = np.zeros(rec_len + binder_len, dtype=int)
            residue_idx_i[:rec_len] = np.arange(1, rec_len + 1)
            residue_idx_i[rec_len:] = np.arange(1, binder_len + 1)

            # 随机命名
            unique_id = uuid.uuid4().hex[:8]





            prot_saved_path = atom37_to_pdb(
                save_to=os.path.join(
                    self.inference_write_dir,
                    f'{filename_prefix}_{i}_{unique_id}.pdb',
                ),
                atom_positions=atom37_pos[i],
                aatype=aatypes_1[i],
                chain_index=chain_idx_i,
                residue_index=residue_idx_i,
                no_indexing=True,
                overwrite=True,
            )


            # PDB Fixer 逻辑
            if self.flowmatcher_cfg.fix:
                fixed_pdbFile = prot_saved_path
                try:
                    fixer = PDBFixer(filename=fixed_pdbFile)
                    fixer.removeHeterogens()
                    fixer.findNonstandardResidues()
                    fixer.replaceNonstandardResidues()
                    fixer.findMissingResidues()
                    fixer.findMissingAtoms()
                    fixer.addMissingAtoms(seed=42)


                    # try:
                    #     fixer.addMissingHydrogens(7.0)
                    #     forcefield = app.ForceField('amber14/protein.ff14SB.xml', 'implicit/gbn2.xml')
                    #
                    #     system = forcefield.createSystem(fixer.topology,
                    #                                      nonbondedMethod=app.NoCutoff,
                    #                                      constraints=app.HBonds)
                    #
                    #     integrator = openmm.LangevinMiddleIntegrator(300*unit.kelvin,
                    #                                                  1/unit.picosecond,
                    #                                                  0.004*unit.picoseconds)
                    #
                    #     simulation = app.Simulation(fixer.topology, system, integrator)
                    #     simulation.context.setPositions(fixer.positions)
                    #
                    #     print(f"Minimizing energy for {fixed_pdbFile}...")
                    #     simulation.minimizeEnergy(maxIterations=500)
                    #
                    #     fixer.positions = simulation.context.getState(getPositions=True).getPositions()
                    #
                    # except Exception as e_min:
                    #     print(f"Warning: Energy minimization failed for {fixed_pdbFile}, saving un-minimized structure. Error: {e_min}")

                    if fixed_pdbFile.endswith('.pdb'):
                        PDBFile.writeFile(fixer.topology, fixer.positions, open(fixed_pdbFile, 'w'), keepIds=True)
                    elif fixed_pdbFile.endswith('.cif'):
                        PDBxFile.writeFile(fixer.topology, fixer.positions, open(fixed_pdbFile, 'w'), keepIds=True)
                except Exception as e:
                    print(f"PDBFixer failed for {fixed_pdbFile}: {e}")

            if isinstance(self.logger, WandbLogger):
                self.validation_epoch_samples.append(
                    [prot_saved_path, self.global_step, wandb.Molecule(prot_saved_path)]
                )
from data.common import protein

def _traj_to_numpy(x, name="traj", kind="pos"):
    """
    kind:
      - "pos": expect each frame [B,N,37,3] or [N,37,3]
      - "aa":  expect each frame [B,N], [N], [B,N,21], [N,21]
    """
    def _to_np(t):
        if torch.is_tensor(t):
            return t.detach().cpu().numpy()
        if isinstance(t, np.ndarray):
            return t
        raise TypeError(f"{name}: unsupported element type {type(t)}")

    if isinstance(x, (list, tuple)):
        if len(x) == 0:
            raise ValueError(f"{name} is empty")

        kept = []
        dropped = 0
        for i, t in enumerate(x):
            arr = _to_np(t)

            if kind == "pos":
                ok = (arr.ndim >= 3 and arr.shape[-2:] == (37, 3))
            elif kind == "aa":
                ok = (arr.ndim >= 1 and (arr.ndim <= 2 or (arr.ndim >= 3 and arr.shape[-1] == 21)))
            else:
                raise ValueError(f"{name}: unknown kind={kind}")

            if ok:
                kept.append(arr)
            else:
                dropped += 1

        if not kept:
            shapes = [tuple(_to_np(t).shape) for t in x]
            raise ValueError(f"{name}: no valid frames for kind={kind}, got shapes={shapes}")

        if dropped > 0:
            print(f"[warn] {name}: dropped {dropped} frame(s) due to shape mismatch")

        return np.stack(kept, axis=0)

    arr = _to_np(x)
    return arr


def write_traj_pdb_with_aatype_traj(
        prot_pos_traj: np.ndarray,   # [T, N, 37, 3]
        file_path: str,
        aatype_traj: np.ndarray = None,  # [T, N] or [T, N, 21]
        overwrite: bool = True,
        no_indexing: bool = True,
        b_factors: np.ndarray = None,
        chain_index=None, residue_index=None
):
    if overwrite:
        max_existing_idx = 0
    else:
        file_dir = os.path.dirname(file_path)
        file_name = os.path.basename(file_path).strip('.pdb')
        existing_files = [x for x in os.listdir(file_dir) if file_name in x]
        max_existing_idx = max([
                                   int(re.findall(r'_(\d+).pdb', x)[0])
                                   for x in existing_files
                                   if re.findall(r'_(\d+).pdb', x)
                               ] + [0])

    if not no_indexing:
        save_path = file_path.replace('.pdb', '') + f'_{max_existing_idx + 1}.pdb'
    else:
        save_path = file_path

    if prot_pos_traj.ndim != 4:
        raise ValueError(f'Expected [T, N, 37, 3], got {prot_pos_traj.shape}')

    with open(save_path, 'w') as f:
        T = prot_pos_traj.shape[0]
        for t in range(T):
            pos37 = prot_pos_traj[t]
            atom37_mask = np.sum(np.abs(pos37), axis=-1) > 1e-7

            aa_t = None
            if aatype_traj is not None:
                aa_t = aatype_traj[t]
                # 若传入的是 [N, 21] 概率/logits，转为类别索引
                if aa_t.ndim == 2 and aa_t.shape[-1] == 21:
                    aa_t = np.argmax(aa_t, axis=-1)
                aa_t = aa_t.astype(int)

            prot = create_full_prot_complex(
                atom37=pos37,
                atom37_mask=atom37_mask,
                aatype=aa_t,
                b_factors=b_factors,
                chain_index=chain_index,
                residue_index=residue_index,
            )
            f.write(protein.to_pdb(prot, model=t + 1, add_end=False))
        f.write('END')

    return save_path



def save_traj(
        # sample: np.ndarray,
        bb_prot_traj: np.ndarray,
        x0_traj: np.ndarray,
        diffuse_mask: np.ndarray,
        output_dir: str,
        aatype = None,
):
    """Writes final sample and reverse diffusion trajectory.

    Args:
        bb_prot_traj: [T, N, 37, 3] atom37 sampled diffusion states.
            T is number of time steps. First time step is t=eps,
            i.e. bb_prot_traj[0] is the final sample after reverse diffusion.
            N is number of residues.
        x0_traj: [T, N, 3] x_0 predictions of C-alpha at each time step.
        aatype: [T, N, 21] amino acid probability vector trajectory.
        res_mask: [N] residue mask.
        diffuse_mask: [N] which residues are diffused.
        output_dir: where to save samples.

    Returns:
        Dictionary with paths to saved samples.
            'sample_path': PDB file of final state of reverse trajectory.
            'traj_path': PDB file os all intermediate diffused states.
            'x0_traj_path': PDB file of C-alpha x_0 predictions at each state.
        b_factors are set to 100 for diffused residues and 0 for motif
        residues if there are any.
    """

    # Write sample.
    diffuse_mask = diffuse_mask.astype(bool)
    # sample_path = os.path.join(output_dir, 'sample.pdb')
    prot_traj_path = os.path.join(output_dir, 'bb_traj.pdb')
    x0_traj_path = os.path.join(output_dir, 'x0_traj.pdb')

    # Use b-factors to specify which residues are diffused.
    b_factors = np.tile((diffuse_mask * 100)[:, None], (1, 37))

    # sample_path = write_prot_to_pdb(
    #     sample,
    #     sample_path,
    #     b_factors=b_factors,
    #     no_indexing=True,
    #     aatype=aatype,
    # )
    prot_traj_path = write_prot_to_pdb(
        bb_prot_traj,
        prot_traj_path,
        b_factors=b_factors,
        no_indexing=True,
        aatype=aatype,
    )
    x0_traj_path = write_prot_to_pdb(
        x0_traj,
        x0_traj_path,
        b_factors=b_factors,
        no_indexing=True,
        aatype=aatype
    )
    return {
        # 'sample_path': sample_path,
        'traj_path': prot_traj_path,
        'x0_traj_path': x0_traj_path,
    }


def create_full_prot_complex(
        atom37: np.ndarray,
        atom37_mask: np.ndarray,
        aatype=None,
        b_factors=None,
        chain_index=None,
        residue_index=None,
):
    assert atom37.ndim == 3
    assert atom37.shape[-1] == 3
    assert atom37.shape[-2] == 37
    n = atom37.shape[0]
    if residue_index is None:
        residue_index = np.arange(n)
    if chain_index is None:
        chain_index = np.zeros(n)
    # residue_index = np.arange(n)
    # chain_index = np.zeros(n)
    if b_factors is None:
        b_factors = np.zeros([n, 37])
    if aatype is None:
        aatype = np.zeros(n, dtype=int)
    return protein.Protein(
        atom_positions=atom37,
        atom_mask=atom37_mask,
        aatype=aatype,
        residue_index=residue_index,
        chain_index=chain_index,
        b_factors=b_factors
    )

def create_full_prot(
        atom37: np.ndarray,
        atom37_mask: np.ndarray,
        aatype=None,
        b_factors=None,
):
    assert atom37.ndim == 3
    assert atom37.shape[-1] == 3
    assert atom37.shape[-2] == 37
    n = atom37.shape[0]
    residue_index = np.arange(n)
    chain_index = np.zeros(n)
    if b_factors is None:
        b_factors = np.zeros([n, 37])
    if aatype is None:
        aatype = np.zeros(n, dtype=int)
    return protein.Protein(
        atom_positions=atom37,
        atom_mask=atom37_mask,
        aatype=aatype,
        residue_index=residue_index,
        chain_index=chain_index,
        b_factors=b_factors)


def write_prot_to_pdb(
        prot_pos: np.ndarray,
        file_path: str,
        aatype: np.ndarray=None,
        overwrite=False,
        no_indexing=False,
        b_factors=None,
):
    if overwrite:
        max_existing_idx = 0
    else:
        file_dir = os.path.dirname(file_path)
        file_name = os.path.basename(file_path).strip('.pdb')
        existing_files = [x for x in os.listdir(file_dir) if file_name in x]
        max_existing_idx = max([
                                   int(re.findall(r'_(\d+).pdb', x)[0]) for x in existing_files if re.findall(r'_(\d+).pdb', x)
                                   if re.findall(r'_(\d+).pdb', x)] + [0])
    if not no_indexing:
        save_path = file_path.replace('.pdb', '') + f'_{max_existing_idx+1}.pdb'
    else:
        save_path = file_path
    with open(save_path, 'w') as f:
        if prot_pos.ndim == 4:
            for t, pos37 in enumerate(prot_pos):
                atom37_mask = np.sum(np.abs(pos37), axis=-1) > 1e-7
                prot = create_full_prot(
                    pos37, atom37_mask, aatype=aatype, b_factors=b_factors)
                pdb_prot = protein.to_pdb(prot, model=t + 1, add_end=False)
                f.write(pdb_prot)
        elif prot_pos.ndim == 3:
            atom37_mask = np.sum(np.abs(prot_pos), axis=-1) > 1e-7
            prot = create_full_prot(
                prot_pos, atom37_mask, aatype=aatype, b_factors=b_factors)
            pdb_prot = protein.to_pdb(prot, model=1, add_end=False)
            f.write(pdb_prot)
        else:
            raise ValueError(f'Invalid positions shape {prot_pos.shape}')
        f.write('END')
    return save_path
