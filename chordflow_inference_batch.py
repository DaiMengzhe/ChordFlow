import logging
import os
import time
import glob
import json
import hashlib
import random
import numpy as np
import hydra
import torch
from pytorch_lightning import Trainer
from omegaconf import DictConfig
from pytorch_lightning.utilities.rank_zero import rank_zero_only
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa, three_to_index, index_to_one
import warnings
from pathlib import Path

from model.chordflow_module import ChordFlowModule
from model.weights import configure_inference, get_weights
from data.monomer import read_backbone, sample_monomer, write_sample
from data.binder_prepare import inference_prepare
from data.BinderDataset import PaddingCollate
from data.conditioning import (
    exposed_hotspot_mask,
    hotspot_mask_from_positions,
    interface_hotspot_mask,
)
from utils.tree_utils import map_structure
from utils.device_utils import available_cuda_device_indices
import esm


MODEL_NAME = "esm2_t36_3B_UR50D"


def safe_torch_load(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def get_sequence_from_pdb(pdb_path: Path) -> str:
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", pdb_path)
    sequence = []
    model = structure[0]
    chain = next(model.get_chains())
    for residue in chain:
        if is_aa(residue.get_resname(), standard=True):
            try:
                sequence.append(index_to_one(three_to_index(residue.get_resname())))
            except KeyError:
                warnings.warn(
                    f"Skipping unsupported residue {residue.get_resname()} in {pdb_path}"
                )
    return "".join(sequence)


class ProcessedDataset(torch.utils.data.Dataset):
    def __init__(self, processed_data, copies=10):
        self.processed_data = processed_data
        self.copies = copies
    def __len__(self):
        return self.copies
    def __getitem__(self, idx):
        return self.processed_data


def get_pylogger(name=__name__) -> logging.Logger:
    logger = logging.getLogger(name)
    logging_levels = ("debug", "info", "warning", "error", "exception", "fatal", "critical")
    for level in logging_levels:
        setattr(logger, level, rank_zero_only(getattr(logger, level)))
    return logger


torch.set_float32_matmul_precision('high')
log = get_pylogger(__name__)


def calc_esm_embed(receptor_path):
    pdb_path = Path(receptor_path)
    cache_path = pdb_path.parent / f"{pdb_path.stem}_esm2_3B_embedding.pt"

    if cache_path.exists():
        log.info(f"Found cached ESM embedding: {cache_path}")
        try:
            esm_embedding = safe_torch_load(cache_path, map_location='cpu')
            if isinstance(esm_embedding, torch.Tensor):
                esm_embedding = esm_embedding.cpu().numpy()
            return esm_embedding
        except Exception as e:
            log.warning(f"Failed to load cache, re-calculating... Error: {e}")

    log.info(f"Calculating ESM-2 embedding for {receptor_path}...")
    model, alphabet = esm.pretrained.load_model_and_alphabet(MODEL_NAME)
    model.eval()
    if torch.cuda.is_available(): model = model.cuda()
    batch_converter = alphabet.get_batch_converter()

    sequence = get_sequence_from_pdb(receptor_path)
    if len(sequence) == 0:
        raise ValueError(f"No standard amino-acid sequence found in {receptor_path}")

    data = [("receptor", sequence)]
    batch_labels, batch_strs, batch_tokens = batch_converter(data)
    if torch.cuda.is_available(): batch_tokens = batch_tokens.cuda()

    with torch.no_grad():
        results = model(batch_tokens, repr_layers=[model.num_layers], return_contacts=False)

    token_representations = results["representations"][model.num_layers]
    esm_embedding = token_representations[0, 1 : len(sequence) + 1].cpu().numpy()

    torch.save(esm_embedding, cache_path)
    del model
    torch.cuda.empty_cache()
    return esm_embedding


class InferenceRunner:
    def __init__(self, cfg: DictConfig):
        self._cfg = cfg
        self.inference_cfg = cfg.inference
        ckpt_path = cfg.inference.ckpt_path

        self.devices = available_cuda_device_indices(self.inference_cfg.num_gpus)
        log.info(f"Using devices: {self.devices}")

        self.trainer = Trainer(
            accelerator="gpu" if self.inference_cfg.use_gpu and torch.cuda.is_available() else "cpu",
            strategy="auto", devices=(self.devices or 1) if self.inference_cfg.use_gpu and torch.cuda.is_available() else 1,
            inference_mode=True, logger=False, enable_progress_bar=False
        )

        self.chordflow_module = ChordFlowModule.load_weights_from_checkpoint(
            checkpoint_path=ckpt_path,
            cfg=self._cfg,
        )

        self.chordflow_module.eval()
        self.chordflow_module.inference_cfg = self.inference_cfg
        self.receptor_cache = {}

    @property
    def inference_dir(self):
        return self.chordflow_module.inference_dir

    def prepare_receptor(self, pdb_path, hotspots=None, precomputed_esm=None):
        task = self.inference_cfg.task

        if precomputed_esm is not None:
            esm_embedding = precomputed_esm
        else:
            esm_embedding = calc_esm_embed(receptor_path=pdb_path)

        output_chain_feats = inference_prepare(pdb_path, task=task)
        length_receptor = int(output_chain_feats['length_receptor'])
        total_len = int(output_chain_feats['length_all'])
        esm_embedding = np.asarray(esm_embedding)
        if esm_embedding.shape != (length_receptor, 2560) or not np.isfinite(esm_embedding).all():
            raise ValueError(
                f"Expected finite receptor ESM features of shape {(length_receptor, 2560)}, "
                f"got {esm_embedding.shape}"
            )
        max_hotspots = self.inference_cfg.get('max_hotspots', 8)

        if hotspots is not None:
            hotspot_mask = hotspot_mask_from_positions(
                hotspots,
                total_len,
                receptor_len=length_receptor,
                max_hotspots=max_hotspots,
            )
            source = 'user-provided positions'
        elif task == 'binder_design':
            hotspot_mask = exposed_hotspot_mask(
                output_chain_feats['trans_1'],
                length_receptor,
                num_hotspots=int(
                    self.inference_cfg.get('auto_hotspot_count', 1)
                ),
                exposed_fraction=float(
                    self.inference_cfg.get('exposed_fraction', 0.25)
                ),
            )
            source = 'automatic exposed-residue selection'
        elif task in ['inverse_design', 'forward_predict']:
            hotspot_mask = interface_hotspot_mask(
                output_chain_feats['trans_1'],
                length_receptor,
                distance_threshold=float(
                    self.inference_cfg.get('interface_distance_threshold', 8.0)
                ),
                max_hotspots=max_hotspots,
            )
            source = 'automatic receptor--binder interface detection'
        else:
            raise ValueError(f'Unknown task: {task}')

        selected_positions = (
            torch.nonzero(hotspot_mask[:length_receptor], as_tuple=False)
            .flatten()
            .add(1)
            .tolist()
        )
        log.info(f'Hotspots from {source}: {selected_positions}')

        if task in ('inverse_design', 'forward_predict'):
            esm_embedding = np.pad(esm_embedding, ((0, total_len - length_receptor), (0, 0)))

        self.receptor_cache = {
            'esm_embedding': esm_embedding,
            'chain_feats': output_chain_feats,
            'hotspot_mask': hotspot_mask,
            'length_receptor': length_receptor,
            'length_binder': int(output_chain_feats['length_binder']),
        }


    def run_sampling(self, binder_len=None):
        task = self.inference_cfg.task
        num_designs = self.inference_cfg.num_designs
        feats = self.receptor_cache['chain_feats']
        esm_embedding = self.receptor_cache['esm_embedding']
        hotspot_mask = self.receptor_cache['hotspot_mask']
        length_receptor = self.receptor_cache['length_receptor']

        if task == 'binder_design':
            binder_len_int = int(binder_len)
            binder_aatypes = torch.full((binder_len_int,), 20, dtype=feats['aatype_1'].dtype)
            full_aatypes = torch.cat([feats['aatype_1'], binder_aatypes], dim=0)
            binder_rotmats = torch.eye(3).unsqueeze(0).repeat(binder_len_int, 1, 1)
            full_rotmats = torch.cat([feats['rotmats_1'], binder_rotmats], dim=0)
            binder_trans = torch.zeros((binder_len_int, 3), dtype=feats['trans_1'].dtype)
            full_trans = torch.cat([feats['trans_1'], binder_trans], dim=0)
            receptor_mask = torch.zeros((length_receptor,), dtype=torch.float32)
            binder_mask = torch.ones((binder_len_int,), dtype=torch.float32)
            full_fixed_mask = torch.cat([receptor_mask, binder_mask], dim=0)
            binder_chain_idx = torch.ones((binder_len_int,), dtype=feats['chain_idx'].dtype)
            full_chain_idx = torch.cat([feats['chain_idx'], binder_chain_idx], dim=0)
            last_res_idx = feats['residue_idx'][-1]
            binder_res_idx = torch.arange(1, binder_len_int + 1) + last_res_idx + 200
            full_res_idx = torch.cat([feats['residue_idx'], binder_res_idx], dim=0)
            esm_dim = esm_embedding.shape[-1]
            binder_esm = np.zeros((binder_len_int, esm_dim), dtype=esm_embedding.dtype)
            full_esm_embedding = np.concatenate([esm_embedding, binder_esm], axis=0)
            binder_hotspots = torch.zeros((binder_len_int,), dtype=hotspot_mask.dtype)
            full_hotspot_mask = torch.cat([hotspot_mask, binder_hotspots], dim=0)

            processed_data = {
                'aatypes_1': full_aatypes, 'rotmats_1': full_rotmats, 'trans_1': full_trans,
                'chain_idx': full_chain_idx, 'residue_idx': full_res_idx,
                'res_mask': torch.ones(full_aatypes.shape[0]), 'fixed_mask': full_fixed_mask,
                'length_all': length_receptor + binder_len_int, 'length_binder': binder_len_int,
                'length_receptor': length_receptor, 'hotspots': full_hotspot_mask,
                'esm2_embedding': full_esm_embedding,
            }

        elif task in ['inverse_design', 'forward_predict']:
            processed_data = {
                'aatypes_1': feats['aatype_1'], 'rotmats_1': feats['rotmats_1'], 'trans_1': feats['trans_1'],
                'chain_idx': feats['chain_idx'], 'residue_idx': feats['residue_idx'],
                'res_mask': feats['res_mask'], 'fixed_mask': feats['fixed_mask'],
                'length_all': feats['length_all'], 'length_binder': feats['length_binder'],
                'length_receptor': length_receptor, 'hotspots': hotspot_mask,
                'esm2_embedding': esm_embedding,
            }

        processed_data = map_structure(
            lambda x: torch.as_tensor(x, dtype=torch.long) if isinstance(x, np.ndarray) and x.dtype in [np.int32, np.int64]
            else torch.as_tensor(x, dtype=torch.float32) if not isinstance(x, torch.Tensor) else x,
            processed_data
        )

        eval_dataset = ProcessedDataset(processed_data, copies=num_designs)
        dataloader = torch.utils.data.DataLoader(
            eval_dataset, batch_size=num_designs, shuffle=False, drop_last=False,
            num_workers=0, collate_fn=PaddingCollate(),
        )
        self.trainer.predict(self.chordflow_module, dataloaders=dataloader)


def extract_sequence_from_fasta(fasta_path):
    seq = []
    with open(fasta_path, 'r') as f:
        for line in f:
            if not line.startswith(">"):
                seq.append(line.strip())
    return "".join(seq)


def run_monomers(cfg, spec, pdb_files, out_dir, metadata):
    device = torch.device("cuda" if cfg.inference.use_gpu and torch.cuda.is_available() else "cpu")
    module = ChordFlowModule.load_weights_from_checkpoint(cfg.inference.ckpt_path, cfg)
    model = module.chord_flow.to(device).eval()
    noise = cfg.monomer.noise
    if noise is None:
        noise = spec.inverse_noise if cfg.task == "inverse_design" else 20.0
    metadata.update(noise=noise, temperature=cfg.monomer.temperature, device=str(device))
    if not pdb_files:
        metadata["monomer_len"] = cfg.monomer_len
    results = []
    for index, pdb in enumerate(pdb_files or [None]):
        backbone = read_backbone(pdb, device) if pdb else None
        prefix = f"{index}_{Path(pdb).stem}" if pdb else f"length_{cfg.monomer_len}"
        for n in range(cfg.inference.num_designs):
            prediction = sample_monomer(
                model, cfg.flowmatcher, cfg.monomer_len, device, backbone=backbone,
                temperature=cfg.monomer.temperature, noise=noise,
            )
            record = write_sample(out_dir, f"{prefix}_sample_{n}", prediction, pdb)
            record.update(weights=cfg.weights, seq_idx=n)
            results.append(record)
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2))
    (out_dir / "all_designed_results.json").write_text(json.dumps(results, indent=2))
    log.info(f"Saved {len(results)} monomer designs to {out_dir}")


@hydra.main(version_base=None, config_path="config", config_name="inference.yaml")
def main_loop(cfg: DictConfig) -> None:
    log.info('Starting batch inference')

    configured_seed = cfg.inference.get('seed', 'random')
    if configured_seed == 'random' or configured_seed is None:
        seed = random.SystemRandom().randrange(0, 2**32)
    else:
        seed = int(configured_seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    log.info(f'Using seed: {seed}')

    # Resolve inputs before allocating a network. Unconditional sampling needs no PDB.
    preset = get_weights(cfg.get("weights", "binder"))
    generation = preset.task(cfg.get("task", "auto")) == "monomer_design"
    pdb_files = [] if generation else sorted(glob.glob(cfg.pdb_path))
    if not generation and not pdb_files:
        raise FileNotFoundError(f"No PDB files matched: {cfg.pdb_path}")
    spec = configure_inference(cfg)
    if not Path(cfg.inference.ckpt_path).is_file():
        raise FileNotFoundError(
            f"Missing {cfg.inference.ckpt_path}. Run python scripts/download_weights.py --weights {cfg.weights}"
        )
    out_dir = Path(cfg.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = dict(seed=seed, inputs=pdb_files, weights=cfg.weights, task=cfg.task,
                    checkpoint=Path(cfg.inference.ckpt_path).name,
                    num_timesteps=cfg.flowmatcher.sampling.num_timesteps)
    log.info(f"Using {cfg.weights} for {cfg.task} with {metadata['num_timesteps']} time points")
    if spec.monomer:
        if cfg.hotspots is not None or cfg.esm_path is not None:
            raise ValueError("Single-chain models do not accept receptor features or hotspots")
        return run_monomers(cfg, spec, pdb_files, out_dir, metadata)
    sampler = InferenceRunner(cfg)

    shared_esm_embedding = None
    esm_path = cfg.get("esm_path", None)

    if esm_path and os.path.exists(esm_path):
        log.info(f"Loading precomputed ESM embedding from: {esm_path}")
        shared_esm_embedding = safe_torch_load(esm_path, map_location='cpu')
        if isinstance(shared_esm_embedding, torch.Tensor):
            shared_esm_embedding = shared_esm_embedding.cpu().numpy()
    elif esm_path:
        raise FileNotFoundError(f"ESM embedding does not exist: {esm_path}")
    else:
        log.info("Computing ESM features for each receptor.")


    log.info(f"Found {len(pdb_files)} PDB files for batch inference.")
    all_results = []
    (out_dir / 'run_metadata.json').write_text(json.dumps(metadata, indent=2))

    for pdb_idx, current_pdb_path in enumerate(pdb_files):
        basename = os.path.basename(current_pdb_path).replace(".pdb", "")
        log.info(f"========== Processing [{pdb_idx+1}/{len(pdb_files)}]: {basename} ==========")
        start_time = time.time()
        input_id = hashlib.sha256(str(Path(current_pdb_path).resolve()).encode()).hexdigest()[:8]
        current_dir = out_dir / f"{basename}_{input_id}" if len(pdb_files) > 1 else out_dir
        current_dir.mkdir(parents=True, exist_ok=True)
        sampler.chordflow_module.flowmatcher_cfg.inference_write_dir = str(current_dir)

        sampler.prepare_receptor(
            pdb_path=current_pdb_path,
            hotspots=cfg.get('hotspots', None),
            precomputed_esm=shared_esm_embedding
        )

        current_binder_len = cfg.get('binder_len', None)
        sampler.run_sampling(binder_len=current_binder_len)

        num_designs = cfg.inference.get('num_designs', 4)
        for seq_idx in range(num_designs):
            record = {'name': f'{basename}_model_{seq_idx}', 'seq_idx': seq_idx,
                      'input_pdb': current_pdb_path, 'weights': cfg.weights}
            if cfg.task == 'inverse_design':
                fasta_path = current_dir / f'inverse_design_{seq_idx}.fasta'
                if not fasta_path.exists():
                    raise RuntimeError(f"Expected FASTA was not generated: {fasta_path}")
                record['sequence'] = extract_sequence_from_fasta(fasta_path)
                new_path = current_dir / f'{basename}_design_{seq_idx}.fasta'
                fasta_path.replace(new_path)
                record['fasta_path'] = str(new_path)
            else:
                structures = sorted(current_dir.glob(f'{cfg.task}_{seq_idx}_*.pdb'),
                                    key=lambda p: p.stat().st_mtime_ns)
                if not structures:
                    raise RuntimeError(f"No structure generated for {basename}, design {seq_idx}")
                record['pdb_path'] = str(structures[-1])
            all_results.append(record)

        elapsed_time = time.time() - start_time
        log.info(f"Finished {basename} in {elapsed_time:.2f}s")

        torch.cuda.empty_cache()

    final_json_path = os.path.join(out_dir, "all_designed_results.json")
    with open(final_json_path, 'w') as f:
        json.dump(all_results, f, indent=4)

    log.info("========== Batch inference complete ==========")
    log.info(f"Saved {len(all_results)} designs to {final_json_path}")


if __name__ == '__main__':
    main_loop()
