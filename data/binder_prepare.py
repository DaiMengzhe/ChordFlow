import os.path
from typing import Optional
import numpy as np
import torch
from data.common import data_transforms, residue_constants
from data.common.protein import from_pdb_path, parse_pdb, get_torsion_angle
from data.common.rigid_utils import Rigid
from data.common.residue_constants import BBHeavyAtom
from utils.tree_utils import map_structure



CA_IDX = residue_constants.atom_order['CA']
DTYPE_MAPPING = {
    'aatype': torch.long,
    'atom_positions': torch.double,
    'atom_mask': torch.double,
}


def is_increasing(tensor):
    return (torch.diff(tensor) >= 0).all()



class ProteinFeatureTransform:

    def __init__(self,
                 unit: Optional[str] = 'angstrom',
                 truncate_length: Optional[int] = None,
                 strip_missing_residues: Optional[bool] = True,
                 recenter_and_scale: Optional[bool] = False,
                 eps: float = 1e-8
                 ):
        if unit not in ['angstrom', 'nm', 'nanometer']:
            raise ValueError('unit must be either "angstrom", "nm" or "nanometer"')

        if unit == 'angstrom':
            self.unit = 1.0
        elif unit == 'nm' or unit == 'nanometer':
            self.unit = 0.1
        else:
            raise ValueError(f"Invalid unit: {unit}")


        if truncate_length is not None:
            if not isinstance(truncate_length, int):
                raise ValueError('truncate_length must be an integer')
            assert truncate_length > 0, f"Invalid truncate_length: {truncate_length}"
        self.truncate_length = truncate_length

        self.strip_missing_residues = strip_missing_residues
        self.recenter_and_scale = recenter_and_scale
        self.eps = eps


    def __call__(self, chain_feats):
        chain_feats = self.patch_feats(chain_feats)

        if self.strip_missing_residues:
            chain_feats = self.strip_ends(chain_feats)

        if self.truncate_length is not None:
            chain_feats = self.random_truncate(chain_feats, max_len=self.truncate_length)

        # Recenter and scale atom positions
        if self.recenter_and_scale:
            chain_feats = self.recenter_and_scale_coords(chain_feats, coordinate_scale=self.unit,
                                                         eps=self.eps)

        # Map to torch Tensor
        chain_feats = self.map_to_tensors(chain_feats)

        # Add extra features from AF2
        chain_feats = self.protein_data_transform(chain_feats)

        # ** refer to line 170 in pdb_data_loader.py **
        return chain_feats

    @staticmethod
    def patch_feats(chain_feats):

        seq_mask = chain_feats['atom_mask'][:, CA_IDX]  # a little hack here
        # residue_idx = np.arange(seq_mask.shape[0], dtype=np.int64)
        residue_idx = chain_feats['residue_index']  # start from 0, possibly has chain break
        # Find the points where the residue_index is not increasing
        residue_idx = torch.as_tensor(residue_idx)
        diff = torch.diff(residue_idx)
        breaks = torch.where(diff <= 0)[0] + 1

        # Add start and end indices to breaks
        breaks = torch.cat((torch.tensor([0]), breaks, torch.tensor([len(residue_idx)])))

        # Initialize the adjusted residue_index with the same shape
        adjusted_residue_idx = torch.zeros_like(residue_idx)

        # Vectorized operation to compute the adjusted indices for all segments
        for i in range(len(breaks) - 1):
            start, end = breaks[i], breaks[i + 1]
            segment = residue_idx[start:end]
            adjusted_residue_idx[start:end] = segment - segment.min()

        patch_feats = {
            'seq_mask': seq_mask,
            'residue_mask': seq_mask,
            'residue_idx': adjusted_residue_idx,
            'fixed_mask': np.zeros_like(seq_mask),
            'sc_ca_t': np.zeros(seq_mask.shape + (3,)),
        }
        chain_feats.update(patch_feats)
        chain_feats['chain_breaks'] = breaks
        return chain_feats

    @staticmethod
    def strip_ends(chain_feats):
        # Strip missing residues on both ends
        modeled_idx = np.where(chain_feats['aatype'] != 20)[0]
        min_idx, max_idx = np.min(modeled_idx), np.max(modeled_idx)
        chain_feats = map_structure(
            lambda x: x[min_idx: (max_idx + 1)], chain_feats)
        return chain_feats

    @staticmethod
    def random_truncate(chain_feats, max_len):
        L = chain_feats['aatype'].shape[0]
        if L > max_len:
            # Randomly truncate
            start = np.random.randint(0, L - max_len + 1)
            end = start + max_len
            chain_feats = map_structure(
                lambda x: x[start: end], chain_feats)
        return chain_feats

    @staticmethod
    def map_to_tensors(chain_feats):
        chain_feats = {k: torch.as_tensor(v) for k, v in chain_feats.items()}
        # Alter dtype
        for k, dtype in DTYPE_MAPPING.items():
            if k in chain_feats:
                chain_feats[k] = chain_feats[k].type(dtype)
        return chain_feats


    @staticmethod
    def recenter_and_scale_coords(chain_feats, coordinate_scale, eps=1e-8):
        # recenter and scale atom positions
        # binder_bb_pos = chain_feats['atom_positions'][:, CA_IDX][chain_feats['chain_breaks'][1]:]
        #
        # bb_center = np.sum(binder_bb_pos, axis=0) / (np.sum(chain_feats['seq_mask'][chain_feats['chain_breaks'][1]:]) + eps)


        receptor_bb_pos = chain_feats['atom_positions'][:, CA_IDX][:chain_feats['chain_breaks'][1]]

        bb_center = np.sum(receptor_bb_pos, axis=0) / (
                    np.sum(chain_feats['seq_mask'][:chain_feats['chain_breaks'][1]]) + eps)

        centered_pos = chain_feats['atom_positions'] - bb_center[None, None, :]
        scaled_pos = centered_pos * coordinate_scale
        chain_feats['atom_positions'] = scaled_pos * chain_feats['atom_mask'][..., None]
        return chain_feats


    @staticmethod
    def protein_data_transform(chain_feats):
        chain_feats.update(
            {
                "all_atom_positions": chain_feats["atom_positions"],
                "all_atom_mask": chain_feats["atom_mask"],
            }
        )

        if is_increasing(chain_feats['residue_idx']):
            chain_feats = data_transforms.atom37_to_frames(chain_feats)
        else:
            # print('okkkkkkkkkkkkkkkkkk')
            chain_feats = data_transforms.atom37_to_frames_multimer(chain_feats)
        # if chain_feats['num_chains'] > 1:
        #     chain_feats = data_transforms.atom37_to_frames_multimer(chain_feats)
        # else:
        #     chain_feats = data_transforms.atom37_to_frames(chain_feats)
        chain_feats = data_transforms.atom37_to_torsion_angles("")(chain_feats)
        chain_feats = data_transforms.get_backbone_frames(chain_feats)
        chain_feats = data_transforms.get_chi_angles(chain_feats)
        chain_feats = data_transforms.make_atom14_masks(chain_feats)
        chain_feats = data_transforms.make_atom14_positions(chain_feats)

        # Add convenient key
        chain_feats.pop("all_atom_positions")
        chain_feats.pop("all_atom_mask")
        return chain_feats



def calculate_lengths(tensor):
    # Find the points where the tensor is reset to 0
    breaks = torch.where(tensor == 0)[0]
    # Add the end index to breaks
    breaks = torch.cat((breaks, torch.tensor([len(tensor)])))
    # Calculate the lengths of each segment
    lengths = torch.diff(breaks)
    return lengths


def get_structure(pdb_path):
    dir_path = os.path.dirname(pdb_path)
    basename = os.path.basename(pdb_path).split('_')[0]
    binder_path = os.path.join(dir_path, 'binder.pdb')
    receptor_path = os.path.join(dir_path, 'receptor.pdb')
    # binder:
    binder = parse_pdb(binder_path)[0]
    center = torch.sum(binder['pos_heavyatom'][binder['mask_heavyatom'][:, BBHeavyAtom.CA], BBHeavyAtom.CA], dim=0) / (
                torch.sum(binder['mask_heavyatom'][:, BBHeavyAtom.CA]) + 1e-8)
    binder['pos_heavyatom'] -= center[None, None, :]  # translate binder center
    binder['torsion_angle'], binder['torsion_angle_mask'] = get_torsion_angle(binder['pos_heavyatom'],
                                                                        binder['aa'])  # calc angles after translation
    # if len(binder['aa']) < 3 or len(binder['aa']) > 25:  # ignore too short or too long binder
    #     raise ValueError('binder length not in [3,25]')

    # rec
    rec = parse_pdb(receptor_path)[0]
    rec['pos_heavyatom'] = rec['pos_heavyatom'] - center[None, None, :]  # translate binder center
    rec['torsion_angle'], rec['torsion_angle_mask'] = get_torsion_angle(rec['pos_heavyatom'],
                                                                        rec['aa'])  # calc angles after translation
    rec['chain_nb'] += 1



    # meta data
    data = {'id': basename,
            'generate_mask': torch.cat([torch.zeros_like(rec['aa']), torch.ones_like(binder['aa'])], dim=0).bool()}
    for k in rec.keys():
        if isinstance(rec[k], torch.Tensor):
            data[k] = torch.cat([rec[k], binder[k]], dim=0)
        elif isinstance(rec[k], list):
            data[k] = rec[k] + binder[k]
        else:
            raise ValueError(f'Unknown type of {rec[k]}')
    return data



def binder_prepare(pdb_path, binder_len, unit='angstrom', truncate_length=None, strip_missing_residues=True, recenter_and_scale=True):
    # Load protein from pdb file
    protein = from_pdb_path(pdb_path)  # receptor + binder path?  we need to recovery the binder

    # Extract features
    chain_feats = {}
    # chain_feats['num_chains'] = protein.num_chains
    chain_feats['aatype'] = protein.aatype
    chain_feats['atom_positions'] = protein.atom_positions
    chain_feats['atom_mask'] = protein.atom_mask
    chain_feats['residue_index'] = protein.residue_index

    # atom_pos = torch.tensor(protein.atom_positions)
    # Transform features
    transform = ProteinFeatureTransform(unit=unit,
                                        truncate_length=truncate_length,
                                        strip_missing_residues=strip_missing_residues,
                                        recenter_and_scale=recenter_and_scale)
    final_chain_feats = transform(chain_feats)
    res_idx = final_chain_feats['residue_idx']  # start from 0, possibly has chain break
    lengths = calculate_lengths(res_idx)
    residue_mask = final_chain_feats['residue_mask']

    # get receptor and binder lengths
    length_receptor = lengths[0].item()
    # length_binder = lengths[1].item()
    #
    # assert length_receptor >= length_binder, f"Receptor length {length_receptor} is not greater than binder length {length_binder}"

    length_all = binder_len + length_receptor

    fixed_mask = torch.ones(length_all)
    fixed_mask[length_receptor:] = 0

    chain_idx = torch.zeros(length_all)
    chain_idx[length_receptor:] = 1

    output_chain_feats = {}
    # single rep
    output_chain_feats['aatype_1'] = torch.cat([torch.tensor(final_chain_feats['aatype']), torch.tensor([20] * binder_len)], -1)
    output_chain_feats['residue_idx'] = torch.cat([final_chain_feats['residue_idx'], torch.tensor([length_receptor + i for i in range(binder_len)])])
    output_chain_feats['length_receptor'] = length_receptor
    # output_chain_feats['length_binder'] = length_binder
    output_chain_feats['length_all'] = length_all


    output_chain_feats['atom_positions'] = final_chain_feats['atom_positions']


    output_chain_feats['res_mask'] = torch.cat([residue_mask, torch.ones(binder_len)])
    output_chain_feats['chain_idx'] = chain_idx

    # residue_mask[length_binder - 1:] = 0

    output_chain_feats['fixed_mask'] = fixed_mask

    output_chain_feats['backbone_rigid_tensor'] = final_chain_feats['backbone_rigid_tensor']

    rigids_1 = Rigid.from_tensor_4x4(final_chain_feats['backbone_rigid_tensor'])
    rotmats_1 = rigids_1.get_rots().get_rot_mats()
    trans_1 = rigids_1.get_trans()
    output_chain_feats['rotmats_1'] = torch.cat([rotmats_1, torch.stack([torch.eye(3)] * binder_len)])
    output_chain_feats['trans_1'] = torch.cat([trans_1, torch.stack([torch.zeros(3)] * binder_len)])


    output_chain_feats['torsion_angles_sin_cos'] = final_chain_feats['torsion_angles_sin_cos']
    output_chain_feats['alt_torsion_angles_sin_cos'] = final_chain_feats['alt_torsion_angles_sin_cos']

    return output_chain_feats





#
# def inference_prepare(pdb_path, unit='angstrom', truncate_length=None, strip_missing_residues=True, recenter_and_scale=True, task='binder_design'):
#     protein = from_pdb_path(pdb_path)
#
#     chain_feats = {}
#     chain_feats['chain_index'] = protein.chain_index
#     chain_feats['aatype'] = protein.aatype
#     chain_feats['atom_positions'] = protein.atom_positions
#     chain_feats['atom_mask'] = protein.atom_mask
#     chain_feats['residue_index'] = protein.residue_index
#
#     # atom_pos = torch.tensor(protein.atom_positions)
#     # Transform features
#     transform = ProteinFeatureTransform(unit=unit,
#                                         truncate_length=truncate_length,
#                                         strip_missing_residues=strip_missing_residues,
#                                         recenter_and_scale=recenter_and_scale)
#     final_chain_feats = transform(chain_feats)
#     res_idx = final_chain_feats['residue_idx']  # start from 0, possibly has chain break
#     lengths = calculate_lengths(res_idx)
#     residue_mask = final_chain_feats['residue_mask']
#
#     # get receptor and binder lengths
#     length_receptor = lengths[0].item()
#
#
#     # length_binder = lengths[1].item()
#
#     # assert length_receptor >= length_binder, f"Receptor length {length_receptor} is not greater than binder length {length_binder}"
#
#     length_all = len(res_idx)
#
#     fixed_mask = torch.ones(length_all)
#     fixed_mask[length_receptor:] = 0
#
#     chain_idx = torch.zeros(length_all)
#     chain_idx[length_receptor:] = 1
#
#     output_chain_feats = {}
#     # single rep
#     output_chain_feats['aatype_1'] = final_chain_feats['aatype']
#     output_chain_feats['residue_idx'] = final_chain_feats['residue_idx']
#     output_chain_feats['length_receptor'] = length_receptor
#     # output_chain_feats['length_binder'] = length_binder
#     output_chain_feats['length_all'] = length_all
#
#
#     output_chain_feats['atom_positions'] = final_chain_feats['atom_positions']
#
#
#     output_chain_feats['res_mask'] = residue_mask
#     output_chain_feats['chain_idx'] = chain_idx
#
#     # residue_mask[length_binder - 1:] = 0
#
#     output_chain_feats['fixed_mask'] = fixed_mask
#
#     output_chain_feats['backbone_rigid_tensor'] = final_chain_feats['backbone_rigid_tensor']
#
#     rigids_1 = Rigid.from_tensor_4x4(final_chain_feats['backbone_rigid_tensor'])
#     rotmats_1 = rigids_1.get_rots().get_rot_mats()
#     trans_1 = rigids_1.get_trans()
#     output_chain_feats['rotmats_1'] = rotmats_1
#     output_chain_feats['trans_1'] = trans_1
#
#     output_chain_feats['torsion_angles_sin_cos'] = final_chain_feats['torsion_angles_sin_cos']
#     output_chain_feats['alt_torsion_angles_sin_cos'] = final_chain_feats['alt_torsion_angles_sin_cos']
#
#
#
#     return output_chain_feats



def inference_prepare(pdb_path, unit='angstrom', truncate_length=None, strip_missing_residues=True, recenter_and_scale=True, task='binder_design'):
    protein = from_pdb_path(pdb_path)

    chain_feats = {}
    chain_feats['chain_index'] = protein.chain_index
    chain_feats['aatype'] = protein.aatype
    chain_feats['atom_positions'] = protein.atom_positions
    chain_feats['atom_mask'] = protein.atom_mask
    chain_feats['residue_index'] = protein.residue_index

    transform = ProteinFeatureTransform(unit=unit,
                                        truncate_length=truncate_length,
                                        strip_missing_residues=strip_missing_residues,
                                        recenter_and_scale=recenter_and_scale)
    final_chain_feats = transform(chain_feats)

    res_idx = final_chain_feats['residue_idx']
    lengths = calculate_lengths(res_idx)

    # ================= 修改开始 =================
    # 如果任务是 binder_design 并且检测到多于1条链，只保留第一条链（Receptor）
    if task == 'binder_design' and len(lengths) > 1:
        length_first_chain = lengths[0].item()
        original_length = len(res_idx)

        # 遍历 final_chain_feats 中的所有特征张量，将它们切片至第一条链的长度
        for key, value in final_chain_feats.items():
            # 确保是 tensor 且第一维度与原残基总数一致才进行切片
            if hasattr(value, 'shape') and value.shape[0] == original_length:
                final_chain_feats[key] = value[:length_first_chain]

        # 更新局部变量以反映切片后的状态
        res_idx = final_chain_feats['residue_idx']
        lengths = calculate_lengths(res_idx) # 重新计算lengths，此时应该只有1个元素
    # ================= 修改结束 =================

    residue_mask = final_chain_feats['residue_mask']
    length_all = len(res_idx) # 此时 length_all 将只包含第一条链的长度

    fixed_mask = torch.zeros(length_all)
    chain_idx = torch.zeros(length_all)
    length_receptor = 0
    length_binder = 0

    if task == 'binder_design':
        length_receptor = lengths[0].item()
        length_binder = 0
        fixed_mask[:] = 0
        chain_idx[:] = 0

    elif task == 'inverse_design' or task == 'forward_predict':
        if len(lengths) < 2:
            raise ValueError(f"Task is {task}, but detected less than 2 chains in the input PDB.")

        length_receptor = lengths[0].item()
        length_binder = lengths[1].item()

        fixed_mask[length_receptor:] = 1
        chain_idx[length_receptor:] = 1

    else:
        raise ValueError(f"Unknown task: {task}")

    output_chain_feats = {}

    output_chain_feats['aatype_1'] = final_chain_feats['aatype']
    output_chain_feats['residue_idx'] = final_chain_feats['residue_idx']
    output_chain_feats['length_receptor'] = length_receptor
    output_chain_feats['length_binder'] = length_binder
    output_chain_feats['length_all'] = length_all

    output_chain_feats['atom_positions'] = final_chain_feats['atom_positions']
    output_chain_feats['res_mask'] = residue_mask

    output_chain_feats['chain_idx'] = chain_idx
    output_chain_feats['fixed_mask'] = fixed_mask

    output_chain_feats['backbone_rigid_tensor'] = final_chain_feats['backbone_rigid_tensor']

    rigids_1 = Rigid.from_tensor_4x4(final_chain_feats['backbone_rigid_tensor'])
    rotmats_1 = rigids_1.get_rots().get_rot_mats()
    trans_1 = rigids_1.get_trans()
    output_chain_feats['rotmats_1'] = rotmats_1
    output_chain_feats['trans_1'] = trans_1

    output_chain_feats['torsion_angles_sin_cos'] = final_chain_feats['torsion_angles_sin_cos']
    output_chain_feats['alt_torsion_angles_sin_cos'] = final_chain_feats['alt_torsion_angles_sin_cos']

    return output_chain_feats
