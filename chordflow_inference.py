import logging
import os
import time
import numpy as np
import hydra
import torch
import GPUtil
import tree
import pytorch_lightning as pl
from pytorch_lightning import Trainer
from omegaconf import DictConfig
from pytorch_lightning.utilities.rank_zero import rank_zero_only
from Bio.PDB import NeighborSearch, PDBIO, PDBParser, Select
from model.chordflow_module import ChordFlowModule
from data.binder_prepare import inference_prepare
from data.BinderDataset import PaddingCollate
from data.atom2pdb import atom37_to_pdb
import esm
from pathlib import Path
from Bio.PDB.Polypeptide import is_aa, three_to_index, index_to_one
import warnings
import random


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
    """Initializes multi-GPU-friendly python command line logger."""
    logger = logging.getLogger(name)
    logging_levels = ("debug", "info", "warning", "error", "exception", "fatal", "critical")
    for level in logging_levels:
        setattr(logger, level, rank_zero_only(getattr(logger, level)))

    return logger




def _process_surf_row(surf_file_path, seq_len):

    surface_type = torch.zeros(seq_len, dtype=torch.int)
    pdbparser = PDBParser(QUIET=True)
    structure = pdbparser.get_structure('PDB', surf_file_path)

    seen_residues = set()

    for model in structure:
        for chain in model:
            for residue in chain:
                if residue:
                    res_id = residue.get_id()
                    if res_id[0] != ' ':
                        continue

                    seq_num = res_id[1]
                    if seq_num not in seen_residues:
                        if 0 < seq_num <= seq_len:
                            surface_type[seq_num - 1] = 1
                            seen_residues.add(seq_num)

    return surface_type

class PocketSelect(Select):
    def __init__(self, target_chain_id, residue_list):
        self.target_chain_id = target_chain_id
        self.residue_set = set(residue_list)

    def accept_chain(self, chain):
        if chain.get_id() == self.target_chain_id:
            return 1
        return 0

    def accept_residue(self, residue):
        if residue.get_id()[0] != ' ':
            return 0

        seq_id = residue.get_id()[1]
        if seq_id in self.residue_set:
            return 1
        return 0

def get_pocket_residues_and_save(original_pdb_path, output_pocket_path, dist_threshold=6.0):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("complex", original_pdb_path)
    model = structure[0]

    try:
        chain_a = model['A']
        chain_b = model['B']
    except KeyError as e:
        print("Error: chain not found in PDB file.")
        return None, 0

    atoms_b = []
    for res in chain_b:
        if 'CA' in res:
            atoms_b.append(res['CA'])

    if not atoms_b:
        print("Error: no CA atoms found in chain B.")
        return None, 0

    ns = NeighborSearch(atoms_b)

    pocket_residue_ids = []
    max_seq_num = 0

    for res in chain_a:
        if 'CA' in res:
            if res.get_id()[1] > max_seq_num:
                max_seq_num = res.get_id()[1]

            atom_a = res['CA']
            nearby_atoms = ns.search(atom_a.get_coord(), dist_threshold, level='A')

            if len(nearby_atoms) > 0:
                pocket_residue_ids.append(res.get_id()[1])

    print(
        f"Found {len(pocket_residue_ids)} pocket residues in chain A "
        f"(distance < {dist_threshold} Å)."
    )

    if len(pocket_residue_ids) > 0:
        io = PDBIO()
        io.set_structure(structure)
        selector = PocketSelect(target_chain_id='A', residue_list=pocket_residue_ids)
        io.save(output_pocket_path, selector)
        print(f"Saved pocket structure to {output_pocket_path}")
    else:
        print("No pocket residues found; skipping pocket file save.")

    return pocket_residue_ids, max_seq_num


def extract_residues(pdb_file, residue_list, output_path):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("pdb_structure", pdb_file)

    io = PDBIO()
    io.set_structure(structure)
    io.save(output_path, PocketSelect(target_chain_id='A', residue_list=residue_list))



torch.set_float32_matmul_precision('high')
log = get_pylogger(__name__)


def calc_esm_embed(receptor_path):
    pdb_path = Path(receptor_path)
    cache_path = pdb_path.parent / f"{pdb_path.stem}_esm2_3B_embedding.pt"

    if cache_path.exists():
        print(f"[Info] Found cached ESM embedding: {cache_path}")
        print("[Info] Skipping model load and inference.")
        try:
            esm_embedding = safe_torch_load(cache_path, map_location='cpu')
            if isinstance(esm_embedding, torch.Tensor):
                esm_embedding = esm_embedding.cpu().numpy()
            return esm_embedding
        except Exception as e:
            print(f"[Warning] Failed to load cache, re-calculating... Error: {e}")

    print(f"[Info] Calculating ESM-2 embedding for {receptor_path}...")
    model, alphabet = esm.pretrained.load_model_and_alphabet(MODEL_NAME)
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()

    batch_converter = alphabet.get_batch_converter()
    sequence = get_sequence_from_pdb(receptor_path)
    if len(sequence) == 0:
        raise ValueError(f"No {receptor_path}")

    data = [("receptor", sequence)]
    batch_labels, batch_strs, batch_tokens = batch_converter(data)

    if torch.cuda.is_available():
        batch_tokens = batch_tokens.cuda()

    with torch.no_grad():
        results = model(batch_tokens, repr_layers=[model.num_layers], return_contacts=False)

    token_representations = results["representations"][model.num_layers]
    esm_embedding = token_representations[0, 1 : len(sequence) + 1].cpu().numpy()

    print(f"[Info] Saving ESM embedding to cache: {cache_path}")
    torch.save(esm_embedding, cache_path)

    del model
    torch.cuda.empty_cache()

    return esm_embedding



class InferenceRunner:

    def __init__(self, cfg: DictConfig):
        """Initialize sampler.

        Args:
            cfg: inference config.
        """
        ckpt_path = cfg.inference.ckpt_path



        self._cfg = cfg
        self.inference_cfg = cfg.inference

        self.chordflow_module = ChordFlowModule.load_weights_from_checkpoint(
            checkpoint_path=ckpt_path,
            cfg=self._cfg,
        )

        log.info(pl.utilities.model_summary.ModelSummary(self.chordflow_module))
        self.chordflow_module.eval()
        self.chordflow_module.inference_cfg = self.inference_cfg


    @property
    def inference_dir(self):
        return self.chordflow_module.inference_dir

    def run_sampling(self, pdb_path, hotspots_path=None, hotspots=None, binder_len=None):
        devices = GPUtil.getAvailable(order='memory', limit=8)[:self.inference_cfg.num_gpus]
        log.info(f"Using devices: {devices}")
        task = self.inference_cfg.task
        num_designs = self.inference_cfg.num_designs
        log.info(f'Evaluating {task}')


        if task == 'binder_design':
            esm_embedding = calc_esm_embed(receptor_path=pdb_path)

            if hotspots is not None and not isinstance(hotspots, (list, np.ndarray)):
                if len(hotspots) > 8: hotspots = hotspots[:8]

            if binder_len is None:
                binder_len = random.randint(75, 160)
            if isinstance(binder_len, tuple):
                min_binder_len, max_binder_len = binder_len
                binder_len = self._rng.integers(min_binder_len, max_binder_len + 1)

            output_chain_feats = inference_prepare(pdb_path, task=task)
            length_receptor = output_chain_feats['length_receptor']

            binder_len_int = int(binder_len)

            binder_aatypes = torch.full((binder_len_int,), 20, dtype=output_chain_feats['aatype_1'].dtype)
            full_aatypes = torch.cat([output_chain_feats['aatype_1'], binder_aatypes], dim=0)

            binder_rotmats = torch.eye(3).unsqueeze(0).repeat(binder_len_int, 1, 1)
            full_rotmats = torch.cat([output_chain_feats['rotmats_1'], binder_rotmats], dim=0)

            binder_trans = torch.zeros((binder_len_int, 3), dtype=output_chain_feats['trans_1'].dtype)
            full_trans = torch.cat([output_chain_feats['trans_1'], binder_trans], dim=0)

            receptor_mask = torch.zeros((length_receptor,), dtype=torch.float32)
            binder_mask = torch.ones((binder_len_int,), dtype=torch.float32)
            full_fixed_mask = torch.cat([receptor_mask, binder_mask], dim=0)

            binder_chain_idx = torch.ones((binder_len_int,), dtype=output_chain_feats['chain_idx'].dtype)
            full_chain_idx = torch.cat([output_chain_feats['chain_idx'], binder_chain_idx], dim=0)

            last_res_idx = output_chain_feats['residue_idx'][-1]
            binder_res_idx = torch.arange(1, binder_len_int + 1) + last_res_idx + 200
            full_res_idx = torch.cat([output_chain_feats['residue_idx'], binder_res_idx], dim=0)

            esm_dim = esm_embedding.shape[-1]
            binder_esm = np.zeros((binder_len_int, esm_dim), dtype=esm_embedding.dtype)
            full_esm_embedding = np.concatenate([esm_embedding, binder_esm], axis=0)

            if hotspots is None:
                hotspots = self._rng.choice(output_chain_feats['residue_idx'], size=1, replace=False).tolist()
            if hotspots_path is None:
                basename = os.path.basename(pdb_path)
                dirname = os.path.dirname(pdb_path)
                new_basename = f'{basename.split(".")[0]}_hotspots.pdb'
                hotspots_path = os.path.join(dirname, new_basename)
                new_ori_path = os.path.join(dirname, f'{basename.split(".")[0]}_ori.pdb')

                ori_path = atom37_to_pdb(
                    save_to=new_ori_path,
                    atom_positions=output_chain_feats['atom_positions'].detach().cpu().numpy(),
                    aatype=output_chain_feats['aatype_1'].detach().cpu().numpy(),
                    chain_index=output_chain_feats['chain_idx'].detach().cpu().numpy(),
                    no_indexing=True
                )

                extract_residues(ori_path, hotspots, hotspots_path)


            surface_type_receptor = _process_surf_row(hotspots_path, length_receptor)
            binder_surface = torch.zeros((binder_len_int,), dtype=surface_type_receptor.dtype)
            full_surface_type = torch.cat([surface_type_receptor, binder_surface], dim=0)

            full_ss_type = torch.ones(full_aatypes.shape[0], dtype=torch.int)

            processed_data = {
                'aatypes_1': full_aatypes,
                'rotmats_1': full_rotmats,
                'trans_1': full_trans,
                'chain_idx': full_chain_idx,
                'residue_idx': full_res_idx,
                'res_mask': torch.ones(full_aatypes.shape[0]),
                'fixed_mask': full_fixed_mask,
                'length_all': length_receptor + binder_len_int,
                'length_binder': binder_len_int,
                'length_receptor': length_receptor,
                'hotspots': full_surface_type,
                'esm2_embedding': full_esm_embedding,
                'ss_type': full_ss_type,
            }


        if task == 'inverse_design' or task == 'forward_predict':
            esm_embedding = calc_esm_embed(receptor_path=pdb_path)
            output_chain_feats = inference_prepare(pdb_path, task=task)

            length_receptor = output_chain_feats['length_receptor']
            length_binder = output_chain_feats['length_binder']

            basename = os.path.basename(pdb_path)
            dirname = os.path.dirname(pdb_path)
            new_basename = f'{basename.split(".")[0]}_hotspots.pdb'
            hotspots_path = os.path.join(dirname, new_basename)

            pocket_ids, detected_seq_len = get_pocket_residues_and_save(pdb_path, hotspots_path, dist_threshold=6.0)

            if pocket_ids:

                final_seq_len = detected_seq_len

                surface_type = _process_surf_row(hotspots_path, final_seq_len)



            else:
                surface_type = _process_surf_row(hotspots_path, length_receptor)

            binder_len_int = int(length_binder)
            binder_surface = torch.zeros((binder_len_int,), dtype=surface_type.dtype)
            full_surface_type = torch.cat([surface_type, binder_surface], dim=0)



            processed_data = {
                'aatypes_1': output_chain_feats['aatype_1'],
                'rotmats_1': output_chain_feats['rotmats_1'],
                'trans_1': output_chain_feats['trans_1'],
                'chain_idx': output_chain_feats['chain_idx'],
                'residue_idx': output_chain_feats['residue_idx'],
                'res_mask': output_chain_feats['res_mask'],
                'fixed_mask': output_chain_feats['fixed_mask'],
                'length_all': output_chain_feats['length_all'],
                'length_binder': output_chain_feats['length_binder'],
                'length_receptor': output_chain_feats['length_receptor'],
                'hotspots': full_surface_type,
                'esm2_embedding': esm_embedding,
                'ss_type': torch.ones(output_chain_feats['aatype_1'].shape[0], dtype=torch.int),
            }

        processed_data = tree.map_structure(
            lambda x: torch.as_tensor(x, dtype=torch.long) if isinstance(x, np.ndarray) and x.dtype in [np.int32, np.int64]
            else torch.as_tensor(x, dtype=torch.float32) if not isinstance(x, torch.Tensor) else x,
            processed_data
        )

        eval_dataset = ProcessedDataset(processed_data, copies=num_designs)
        dataloader = torch.utils.data.DataLoader(
            eval_dataset, batch_size=num_designs, shuffle=False, drop_last=False, num_workers=2, collate_fn=PaddingCollate(),
        )

        trainer = Trainer(accelerator="auto", strategy="auto", devices="auto", inference_mode=False)
        trainer.predict(self.chordflow_module, dataloaders=dataloader)

@hydra.main(version_base=None, config_path="config", config_name="inference.yaml")
def main_loop(cfg: DictConfig) -> None:
    log.info(f'Starting inference with {cfg.inference.num_gpus} GPUs')
    log.info("Loading model and weights into memory...")
    sampler = InferenceRunner(cfg)

    for i in range(100):
        log.info(f"========== Starting Generation Run {i+1}/100 ==========")
        start_time = time.time()

        if cfg.inference.seed == 'random' or cfg.inference.seed is None or i > 0:
            generated_seed = random.randint(0, 2**32 - 1)
            cfg.inference.seed = generated_seed
            torch.manual_seed(generated_seed)
            np.random.seed(generated_seed)
            log.info(f"Using Random Seed: {generated_seed}")
        else:
            torch.manual_seed(cfg.inference.seed)

        current_binder_len = cfg.binder_len
        if current_binder_len is None:
            current_binder_len = random.randint(75, 160)
            log.info(f"Randomly selected binder_len: {current_binder_len}")

        sampler.run_sampling(
            pdb_path=cfg.pdb_path,
            hotspots=cfg.hotspots,
            binder_len=current_binder_len
        )

        elapsed_time = time.time() - start_time
        log.info(f'Run {i+1}/100 finished in {elapsed_time:.2f}s')

        torch.cuda.empty_cache()

if __name__ == '__main__':
    main_loop()
