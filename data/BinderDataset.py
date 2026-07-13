import random
import torch
import tree
import numpy as np
import pandas as pd
import logging
import math
import abc
import pickle
import os
from Bio.PDB.Polypeptide import is_aa
from Bio.PDB import PDBParser
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.utils.data.distributed import DistributedSampler, dist
from typing import Any
# from lightning import LightningDataModule
from collections import defaultdict
from torch_geometric.data import HeteroData
from torch.utils.data._utils.collate import default_collate
from typing import List, Iterator
import pytorch_lightning as pl


import re


class SecondaryStructureEncoder:
    """
    一个完整的模块，用于解析DSSP报告，将多条链的二级结构序列合并、
    映射为单一的整数张量，并为Embedding层做准备。
    """

    def __init__(self):
        # 1. 扩充词汇表，加入 <sep> 作为链之间的分隔符
        self.vocab = ['H', 'E', 'L']  # H=0, E=1, L=2, <sep>=3, <pad>=4

        # 自动创建映射字典
        self.token_to_idx = {token: i for i, token in enumerate(self.vocab)}
        self.idx_to_token = {i: token for i, token in enumerate(self.vocab)}

        # 获取关键token的索引
        self.vocab_size = len(self.vocab)
        # self.pad_idx = self.token_to_idx['<pad>']
        # self.sep_idx = self.token_to_idx['<sep>']

        # print("编码器初始化成功！")
        # print(f"词汇表: {self.token_to_idx}")
        # print(f"词汇表大小: {self.vocab_size}")

    def parse_dssp_report(self, filepath: str) -> dict:
        """解析 DSSP 报告文件（此方法不变）。"""
        # ... (代码与之前版本完全相同，这里省略以保持简洁)
        chain_sequences = defaultdict(list)
        current_chain = None
        is_parsing_sequence = False
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line: continue
                chain_match = re.match(r'# --- 链 (\w) ---', line)
                if chain_match:
                    current_chain = chain_match.group(1)
                    is_parsing_sequence = False
                    continue
                if line == '二级结构序列:':
                    if current_chain: is_parsing_sequence = True
                    continue
                if line.startswith('摘要统计:') or line.startswith('---'):
                    is_parsing_sequence = False
                    continue
                if is_parsing_sequence and current_chain:
                    chain_sequences[current_chain].append(line)
        return {chain: "".join(seq_parts) for chain, seq_parts in chain_sequences.items()}

    def _encode_string(self, sequence_str: str) -> list[int]:
        """内部辅助函数，将字符串转为整数列表。"""
        return [self.token_to_idx[token] for token in sequence_str]

    def decode(self, tensor: torch.Tensor) -> str:
        """将整数张量解码回二级结构字符串（此方法不变）。"""
        token_sequence = [self.idx_to_token[idx.item()] for idx in tensor]
        return "".join(token_sequence)

    def combine_and_encode(self, parsed_chains: dict, chain_order: list[str]) -> torch.Tensor:
        """
        2. 新增的核心方法：将多条链合并并编码成一个张量。

        Args:
            parsed_chains (dict): `parse_dssp_report` 方法返回的字典。
            chain_order (list[str]): 指定链的合并顺序，例如 ['A', 'B']。

        Returns:
            torch.Tensor: 代表整个复合物的单一整数张量。
        """
        combined_sequence = []
        for i, chain_id in enumerate(chain_order):
            if chain_id not in parsed_chains:
                raise ValueError(f"在文件中未找到链 '{chain_id}'")

            # 添加链的序列
            combined_sequence.extend(list(parsed_chains[chain_id]))

            # 如果不是最后一条链，则在后面添加分隔符
            # if i < len(chain_order) - 1:
            #     combined_sequence.append('<sep>')

        # 将组合后的列表（包含<sep>）转换为整数列表
        integer_sequence = [self.token_to_idx[token] for token in combined_sequence]

        return torch.tensor(integer_sequence, dtype=torch.long)

ss_encoder = SecondaryStructureEncoder()

def remove_disconnected_surface_nodes(data, inplace=True):
    """
    Removes disconnected surface nodes from a HeteroData object.

    Parameters:
    - data (HeteroData): The input data object.
    - inplace (bool): Whether to modify the data in place or return a new copy.

    Returns:
    - HeteroData or None: The modified data object if not inplace, otherwise None.
    """
    if not inplace:
        data = data.clone()

    # Step 1: Identify connected surface nodes
    connected_surface_nodes = data['receptor', 'inter', 'surface'].edge_index[1].unique()

    # Step 2: Create a mapping from original to new node indices
    node_map = torch.zeros(data['surface'].num_nodes, dtype=torch.long)
    node_map[connected_surface_nodes] = torch.arange(len(connected_surface_nodes))

    # Step 3: Update surface node features
    surface_data = data['surface']
    surface_data['hp'] = surface_data['hp'][connected_surface_nodes]
    surface_data['hbond'] = surface_data['hbond'][connected_surface_nodes]
    surface_data['pos'] = surface_data['pos'][connected_surface_nodes]

    # Step 4: Remove 'center' and 'norm' fields if they exist
    if 'center' in surface_data:
        surface_data.pop('center')
    if 'norm' in surface_data:
        surface_data.pop('norm')

    # Step 5: Remap edge indices for the ('receptor', 'inter', 'surface') edge type
    edge_index_surface = data['receptor', 'inter', 'surface'].edge_index[1]
    new_edge_index_surface = node_map[edge_index_surface]
    data['receptor', 'inter', 'surface'].edge_index[1] = new_edge_index_surface

    # Step 6: Update the number of surface nodes
    # surface_data.num_nodes = len(connected_surface_nodes)

    return data



def _process_csv_row(processed_file_path, esm2_path):

    # prot_feats, _ = read_pkl(processed_file_path)
    result = read_pkl(processed_file_path)

    if isinstance(result, (tuple, list)):
        prot_feats = result[0]
    else:
        prot_feats = result

    trans_1 = prot_feats['trans_1']
    rotmats_1 = prot_feats['rotmats_1']

    n_res = trans_1.shape[0]

    esm2_zeros = read_pkl(esm2_path)
    n_rec, embed_dim = esm2_zeros.shape[0], esm2_zeros.shape[1]

    esm2_embedding = torch.zeros((n_res, embed_dim), dtype=torch.float32)

    esm2_embedding[:n_rec, :] = torch.as_tensor(esm2_zeros, dtype=esm2_embedding.dtype, device=esm2_embedding.device)

    # TODO:



    atom37_pos = prot_feats['atom_positions']



    if torch.isnan(trans_1).any() or torch.isnan(rotmats_1).any():
        raise ValueError(f'Found NaNs in {processed_file_path}')

    # surfs, receptor, edge_index = data1['surface'], data1['receptor'], data1['receptor', 'inter', 'surface'].edge_index

    # surface, surf_rec_edges = surf_data['surface'], surf_data['receptor', 'inter', 'surface'].edge_index  # 从0开始
    #
    # surf_feats_1 = surface['hp']
    # surf_feats_2 = surface['hbond']
    #
    # surf_feats = torch.cat([surf_feats_1, surf_feats_2], dim=-1)
    #
    # surf_pos = surface['pos']
    length_receptor = prot_feats['length_receptor'] - 1


    # 1. 选择 Receptor 的 C-alpha 坐标
    # trans_1 存储的就是每个残基的 C-alpha 坐标
    receptor_ca_coords = trans_1[:length_receptor]

    # 2. 计算 Receptor 的几何中心
    # dim=0 表示沿着残基维度求平均，得到一个 (3,) 的中心坐标向量
    receptor_center = torch.mean(receptor_ca_coords, dim=0)

    # 3. 将中心向量从所有 C-alpha 坐标中减去
    # PyTorch的广播机制会自动处理: (N, 3) - (3,)
    trans_1 = trans_1 - receptor_center

    # 4. 将同一个中心向量从所有原子的坐标中减去
    # atom37_pos 的形状是 (N, 37, 3)，receptor_center 是 (3,)
    # 我们需要将其 reshape 以便广播: (N, 37, 3) - (1, 1, 3)
    atom37_pos = atom37_pos - receptor_center[None, None, :]

    bb_positions = atom37_pos[:, :3, :]

    residue_idx = prot_feats['residue_idx']
    residue_idx_new = torch.arange(len(residue_idx))
    residue_idx_new[length_receptor:] += 100

    # fixed_mask
    chain_idx = torch.cat([torch.zeros(length_receptor), torch.ones(prot_feats['length_binder'] + 1)])
    fixed_mask = torch.cat([torch.zeros(length_receptor), torch.ones(prot_feats['length_binder'] + 1)])

    input_feats =  {
        # protein
        'aatypes_1': prot_feats['aatype_1'],
        'rotmats_1': rotmats_1,
        'trans_1': trans_1,
        'chain_idx': chain_idx,
        'residue_idx': torch.clone(residue_idx_new),
        'res_mask': prot_feats['res_mask'],
        'fixed_mask': fixed_mask,
        # 'fixed_mask': torch.as_tensor(prot_feats['res_mask'], dtype=torch.float32), #1 - prot_feats['fixed_mask'],
        'length_all': prot_feats['length_all'],
        'length_binder': prot_feats['length_binder'] + 1,
        'length_receptor': length_receptor,
        'bb_pos': bb_positions.float(),
        'esm2_embedding': esm2_embedding,
        # 'torsion_angles_sin_cos': prot_feats['torsion_angles_sin_cos'][:, 0],
        # 'alt_torsion_angles_sin_cos': prot_feats['alt_torsion_angles_sin_cos'],
        # 'atom37_pos': atom37_pos,  # [N CA C O]
        # 'surf_feats': surf_feats,
        # 'surf_pos': surf_pos,
        # 'surf_rec_edges': torch.tensor(surf_rec_edges),
    }

    # selected_slices = [atom37[i, :length] for i, length in enumerate(receptor_len)]
    # angle_selected_slices = [torsion_angles_sin_cos[i, :length] for i, length in enumerate(receptor_len)]
    # aatypes_slices = [aatypes_t[i, :length] for i, length in enumerate(receptor_len)]
    # atom37_input = torch.cat(selected_slices, dim=0)
    # torsion_angles_input = torch.cat(angle_selected_slices, dim=0)
    # aatypes_input = torch.cat(aatypes_slices, dim=0)
    # batch_ids = torch.arange(len(receptor_len))
    # batch_input = torch.repeat_interleave(batch_ids, repeats=receptor_len)

    # 对 input_feats部分中都添加一段20aa长度的空白特征


    # receptor_CA_1 = bb_positions[:prot_feats['length_receptor'], 1, :]
    #
    #
    # binder_CA_1 = bb_positions[prot_feats['length_receptor']:, 1, :]
    #
    # cuttoff = 5.0
    # calc_diff_trans_1 = torch.linalg.norm(
    #     receptor_CA_1[:, None, :] - binder_CA_1[None, :, :], dim=-1
    # )
    #
    # index_dices = torch.where(calc_diff_trans_1 < cuttoff)

    # print(index_dices)

    # Check for generator objects
    # for key, value in input_feats.items():
    #     if isinstance(value, (map, filter)):
    #         print(f"Generator object found in key: {key}")

    # input_feats = tree.map_structure(
    #     lambda x: torch.tensor(x, dtype=torch.long) if isinstance(x, np.ndarray) and x.dtype in [np.int32,
    #                                                                                              np.int64] else torch.tensor(
    #         x, dtype=torch.float32) if not isinstance(x, torch.Tensor) else x,
    #     input_feats
    # )

    input_feats = tree.map_structure(
        lambda x: torch.as_tensor(x, dtype=torch.long) if isinstance(x, np.ndarray) and x.dtype in [np.int32,
                                                                                                    np.int64] else torch.as_tensor(
            x, dtype=torch.float32) if not isinstance(x, torch.Tensor) else x,
        input_feats
    )

    # input_feats.update({'surf_graph': remove_disconnected_surface_nodes(surf_data)})
    return input_feats


def _process_surf_select(index_dices, seq_len):
    # TODO：后续几轮训练可以更改这里的surface_type  选择概率来做  或者随机抽选几个surface
    # print('seq_len:', seq_len)
    # print(index_dices[0].shape)

    surface_type = torch.zeros(seq_len, dtype=torch.int)

    contact_indices = index_dices[0].unique()

    # print(contact_indices)
    if random.random() < 0.5:
        sample_ratio = random.uniform(0.3, 0.7)
        num_samples = max(1, int(len(contact_indices) * sample_ratio))

        selected_indices = contact_indices[torch.randperm(len(contact_indices))[: num_samples]]

        # print('surface_type[selected_indices]:', surface_type[selected_indices])

        # print('select: ', selected_indices)

        surface_type[selected_indices] = 1
        # print('surface_type:', surface_type.shape)

    else:
        surface_type[contact_indices] = 1



    return surface_type


# def _process_surf_row(surf_file_path, seq_len):
#     # TODO：后续几轮训练可以更改这里的surface_type  选择概率来做  或者随机抽选几个surface
#
#     surface_type = torch.zeros(seq_len, dtype=torch.int)
#     with open(surf_file_path, 'r') as f:
#         for line in f:
#             index = int(line.strip())
#             if 0 < index < seq_len:
#                 surface_type[index - 1] = 1
#
#     return surface_type
# TODO: 下面函数需要严格对应
def _process_surf_row(surf_file_path, seq_len):
    surface_type = torch.zeros(seq_len, dtype=torch.int)
    pdbparser = PDBParser(QUIET=True)
    structure = pdbparser.get_structure('PDB', surf_file_path)
    residue_numbers = []

    for model in structure:
        for chain in model:
            for residue in chain:
                if is_aa(residue):
                    res_id = residue.get_id()
                    seq_num = res_id[1]
                    residue_numbers.append(seq_num)
                    if random.random() > 0.5:
                        surface_type[seq_num - 1] = 1


    return surface_type



class BaseDataset(Dataset):
    def __init__(
            self,
            *,
            dataset_cfg,
            is_training,
            # task,
    ):
        self._log = logging.getLogger(__name__)
        self._is_training = is_training
        self._dataset_cfg = dataset_cfg
        # self.task = task

        # 读取csv文件
        self.raw_csv = pd.read_csv(self.dataset_cfg.csv_path)

        # 筛选csv文件  可选选择长度等
        metadata_csv = self._filter_metadata(self.raw_csv)
        # 简单排个序
        metadata_csv = metadata_csv.sort_values(
            'seq_len', ascending=False)

        # 分割数据集
        self._create_split(metadata_csv)
        self._cache = {}
        self._rng = np.random.default_rng(seed=self._dataset_cfg.seed)

    @property
    def is_training(self):
        return self._is_training

    @property
    def dataset_cfg(self):
        return self._dataset_cfg

    def __len__(self):
        return len(self.csv)

    def clear_cache(self):
        self._cache.clear()


    @abc.abstractmethod
    def _filter_metadata(self, raw_csv: pd.DataFrame) -> pd.DataFrame:
        return raw_csv

    def _create_split(self, data_csv):
        # Training or validation specific logic.
        """
        如果是训练集，直接使用所有数据
        如果是验证集，根据配置文件中的max_eval_length和num_eval_lengths来选择
        """
        if self._dataset_cfg.max_eval_length is None:
            eval_lengths = data_csv.seq_len
        else:
            eval_lengths = data_csv.seq_len[
                data_csv.seq_len <= self._dataset_cfg.max_eval_length
                ]
        all_lengths = np.sort(eval_lengths.unique())
        length_indices = (len(all_lengths) - 1) * np.linspace(
            0.0, 1.0, self.dataset_cfg.num_eval_lengths)
        length_indices = length_indices.astype(int)
        eval_lengths = all_lengths[length_indices]
        eval_csv = data_csv[data_csv.seq_len.isin(eval_lengths)]
        # Fix a random seed to get the same split each time.
        eval_csv = eval_csv.groupby('seq_len').sample(
            self.dataset_cfg.samples_per_eval_length,
            replace=True,
            random_state=123
        )
        eval_csv = eval_csv.sort_values('seq_len', ascending=False).copy()
        train_csv = data_csv[~data_csv.index.isin(eval_csv.index)].copy()
        if self.is_training:
            self.csv = train_csv
            self._log.info(
                f'Training: {len(self.csv)} data'
            )
        else:
            self.csv = eval_csv
            self._log.info(
                f'Validation: {len(self.csv)} examples with lengths {eval_lengths}'
            )
        self.csv['index'] = list(range(len(self.csv)))
        # if self.is_training:
        #     self.csv = data_csv
        #     self._log.info(
        #         f'Training: {len(self.csv)} examples')
        # else:
        #     if self._dataset_cfg.max_eval_length is None:
        #         eval_lengths = data_csv.seq_len
        #     else:
        #         eval_lengths = data_csv.seq_len[
        #             data_csv.seq_len <= self._dataset_cfg.max_eval_length
        #             ]
        #     all_lengths = np.sort(eval_lengths.unique())
        #     length_indices = (len(all_lengths) - 1) * np.linspace(
        #         0.0, 1.0, self.dataset_cfg.num_eval_lengths)
        #
        #     length_indices = length_indices.astype(int)
        #     eval_lengths = all_lengths[length_indices]
        #     eval_csv = data_csv[data_csv.seq_len.isin(eval_lengths)]
        #
        #     # Fix a random seed to get the same split each time.
        #     eval_csv = eval_csv.groupby('seq_len').sample(
        #         self.dataset_cfg.samples_per_eval_length,
        #         replace=True,
        #         random_state=123
        #     )
        #     eval_csv = eval_csv.sort_values('seq_len', ascending=False)
        #     self.csv = eval_csv
        #     self._log.info(
        #         f'Validation: {len(self.csv)} examples with lengths {eval_lengths}')
        # self.csv['index'] = list(range(len(self.csv)))



    def process_csv_row(self, csv_row):
        path = csv_row['combined_path']
        surf_path = csv_row['surface_path']

        dssp_path = csv_row['ss_path'] # TODO: 假设存在

        esm2_path = csv_row['embedding_path']

        seq_len = csv_row['seq_len']
        # Large protein files are slow to read. Cache them.
        # use_cache = seq_len > self._dataset_cfg.cache_num_res
        use_cache = False
        # if use_cache and path in self._cache:
        #     return self._cache[path]

        processed_row = _process_csv_row(path, esm2_path)
        surface_type = _process_surf_row(surf_path, seq_len)  # surface type 1 or 0 [N,] 1 is surface 0 is not
        processed_row['hotspots'] = surface_type



        parsed_data = ss_encoder.parse_dssp_report(dssp_path)
        chain_order_to_combine = ['A', 'B']
        combined_tensor = ss_encoder.combine_and_encode(
            parsed_chains=parsed_data,
            chain_order=chain_order_to_combine
        )
        processed_row['ss_type'] = combined_tensor


        if use_cache:
            self._cache[path] = processed_row
        return processed_row



    def __getitem__(self, row_idx):
        # Process data example.
        csv_row = self.csv.iloc[row_idx]
        feats = self.process_csv_row(csv_row)

        feats['path_basename'] = os.path.basename(self.csv['combined_path'].iloc[row_idx])
        return feats






def write_pkl(
        save_path: str, pkl_data: Any, create_dir: bool = False, use_torch=False):
    """Serialize data into a pickle file."""
    if create_dir:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
    if use_torch:
        torch.save(pkl_data, save_path, pickle_protocol=pickle.HIGHEST_PROTOCOL)
    else:
        with open(save_path, 'wb') as handle:
            pickle.dump(pkl_data, handle, protocol=pickle.HIGHEST_PROTOCOL)


def read_pkl(read_path: str, use_torch=False, map_location=None):
    """Read data from a pickle file."""
    #if use_torch:
        #   return torch.load(read_path, map_location=map_location)
    #else:
    with open(read_path, 'rb') as handle:
        return pickle.load(handle)


class LengthBatchSampler:
    def __init__(self, data_source, max_batch_size, max_num_res_squared, shuffle=True, num_replicas=None, rank=None):
        super().__init__()
        self.data_source = data_source
        self.max_batch_size = max_batch_size
        self.max_num_res_squared = max_num_res_squared
        self.shuffle = shuffle
        self.length_to_indices = self._group_by_length()

        # if num_replicas is None:
        #     self.num_replicas = dist.get_world_size() if dist.is_available() else 1
        # else:
        #     self.num_replicas = num_replicas
        #
        # if rank is None:
        #     self.rank = dist.get_rank() if dist.is_available() else 0
        # else:
        #     self.rank = rank

        self.epoch = 0
        self._num_batches = None
        # self._num_batches = math.ceil(len(self.data_source) / self.num_replicas)

    def _group_by_length(self):
        length_to_indices = defaultdict(list)
        for idx, rec_len in enumerate(self.data_source['seq_len']):
            length_to_indices[rec_len].append(idx)

        return length_to_indices

    def __iter__(self):
        if self.shuffle:
            # 在每个 epoch 中动态生成新的随机数种子
            seed = np.random.randint(0, 2 ** 4 - 1) + self.epoch
            self.random_number_generator = np.random.default_rng(seed=seed)
        else:
            self.random_number_generator = np.random.default_rng(seed=123)

        batches = []
        for rec_len, indices in self.length_to_indices.items():
            if self.shuffle:
                self.random_number_generator.shuffle(indices)

            # 计算当前序列长度的最大 batch_size
            current_batch_size = min(self.max_batch_size, self.max_num_res_squared // rec_len ** 2 + 1)
            if current_batch_size <= 0:
                current_batch_size = 1  # 确保 batch_size 至少为 1

            num_batches = math.ceil(len(indices) / current_batch_size)
            for i in range(num_batches):
                batch_tmp = indices[i * current_batch_size:(i + 1) * current_batch_size]
                # batch_indices = batch_tmp['index'].tolist()
                batch_repeats = math.floor(current_batch_size / len(batch_tmp))

                batches.append(batch_tmp * batch_repeats)
        if self.shuffle:
            self.random_number_generator.shuffle(batches)

        # 确保每个进程获得相同数量的批次
        # num_batches = len(batches)
        # self._num_batches = math.ceil(num_batches / self.num_replicas)
        # all_batches = []
        # while len(all_batches) < self._num_batches:
        #     all_batches.extend(batches[self.rank::self.num_replicas])
        #
        # all_batches = all_batches[:self._num_batches]
        self._num_batches = len(batches)
        all_batches = batches[:self._num_batches]

        self.epoch += 1
        return iter(all_batches)

    def __len__(self):
        return self._num_batches


class LengthBatchSampler2(Sampler[List[int]]):
    """
    一个根据样本长度进行批次采样的 Sampler。

    它首先将数据源中的样本按长度分组，然后为每个长度组创建批次。
    这样做的好处是，同一个批次内的所有样本长度都相同，从而无需 padding，
    极大地提高了计算效率，尤其是在处理变长序列的模型（如 Transformer）中。

    它还支持动态批次大小，以控制内存使用，例如：batch_size * length^2 <= constant。
    同时，它完整地支持 PyTorch 的分布式数据并行（DDP）。
    """

    def __init__(self,
                 data_source,
                 max_batch_size: int,
                 max_num_res_squared: int,
                 shuffle: bool = True,
                 num_replicas: int = None,
                 rank: int = None,
                 seed: int = 0):
        """
        Args:
            data_source (Dataset): 数据集对象，需要能通过 `data_source['seq_len']` 获取长度列表。
            max_batch_size (int): 全局最大批次大小。
            max_num_res_squared (int): 用于动态计算批次大小的阈值。
                                       实际批次大小 = min(max_batch_size, max_num_res_squared // (length**2))
            shuffle (bool, optional): 是否在每个 epoch 开始时打乱数据。默认为 True。
            num_replicas (int, optional): 分布式训练中的进程数。如果为 None，则从环境中获取。
            rank (int, optional): 当前进程在分布式训练中的排名。如果为 None，则从环境中获取。
            seed (int, optional): 用于打乱顺序的随机种子。
        """
        if num_replicas is None:
            if not dist.is_available() or not dist.is_initialized():
                num_replicas = 1
            else:
                num_replicas = dist.get_world_size()

        if rank is None:
            if not dist.is_available() or not dist.is_initialized():
                rank = 0
            else:
                rank = dist.get_rank()

        if rank >= num_replicas or rank < 0:
            raise ValueError(f"Invalid rank {rank}, rank should be in the interval [0, {num_replicas - 1}]")

        self.data_source = data_source
        self.max_batch_size = max_batch_size
        self.max_num_res_squared = max_num_res_squared
        self.shuffle = shuffle
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0

        # 1. 按长度对索引进行分组
        self.length_to_indices = self._group_by_length()

        # 2. 预先生成所有批次（只包含索引）
        self.batches = self._generate_batches()

        # 3. 计算每个副本的批次数目
        # 为了让所有 DDP 进程同步，每个进程必须处理相同数量的批次。
        # 我们通过 "填充" 批次列表（在列表末尾重复添加一些批次）来实现这一点。
        self.num_samples = len(self.batches)
        self.total_size = self.num_samples
        if self.num_replicas > 1:
            # 确保总批次数可以被副本数整除
            num_padding = (self.num_replicas - (self.num_samples % self.num_replicas)) % self.num_replicas
            # 从头开始重复批次来进行填充
            self.batches += self.batches[:num_padding]
            self.total_size = len(self.batches)

        # 每个副本实际处理的批次数
        self.num_batches_per_replica = self.total_size // self.num_replicas

    def _group_by_length(self) -> defaultdict[int, List[int]]:
        """将数据集索引按序列长度分组。"""
        length_to_indices = defaultdict(list)
        # 假设 data_source['seq_len'] 是一个列表或Numpy数组
        for idx, length in enumerate(self.data_source['seq_len']):
            length_to_indices[length].append(idx)
        return length_to_indices

    def _generate_batches(self) -> List[List[int]]:
        """根据长度分组生成所有批次的索引列表。"""
        # 使用与 epoch 和 seed 相关的随机数生成器，确保每个 epoch 的打乱方式不同
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)

        batches = []

        # 为了训练稳定性，最好打乱长度组的处理顺序
        # 否则模型总是先看到短序列，再看到长序列
        length_groups = list(self.length_to_indices.items())
        if self.shuffle:
            # torch.randperm 比 random.shuffle 更适合与 PyTorch 的 RNG 一起使用
            indices = torch.randperm(len(length_groups), generator=g).tolist()
            length_groups = [length_groups[i] for i in indices]

        for rec_len, indices in length_groups:
            if self.shuffle:
                # 打乱当前长度组内的样本顺序
                sub_indices = torch.randperm(len(indices), generator=g).tolist()
                indices = [indices[i] for i in sub_indices]

            # 动态计算当前长度允许的最大 batch_size
            current_batch_size = self.max_num_res_squared // (rec_len * rec_len)
            current_batch_size = max(1, min(self.max_batch_size, current_batch_size))

            # [FIXED] 修正批次创建逻辑
            for i in range(0, len(indices), current_batch_size):
                batches.append(indices[i: i + current_batch_size])

        if self.shuffle:
            # 再次打乱所有批次的顺序，增加随机性
            final_indices = torch.randperm(len(batches), generator=g).tolist()
            batches = [batches[i] for i in final_indices]

        return batches

    def __iter__(self) -> Iterator[List[int]]:
        """返回一个批次索引列表的迭代器。"""
        # 在每个 epoch 开始时重新生成和打乱批次
        if self.shuffle:
            self.batches = self._generate_batches()
            # 重新进行分布式填充
            num_padding = (self.num_replicas - (len(self.batches) % self.num_replicas)) % self.num_replicas
            self.batches += self.batches[:num_padding]
            self.total_size = len(self.batches)
            self.num_batches_per_replica = self.total_size // self.num_replicas

        # 为当前 rank 分配批次
        offset = self.rank * self.num_batches_per_replica
        indices = self.batches[offset: offset + self.num_batches_per_replica]

        # 增加 epoch 计数器，以便下一个 epoch 使用不同的随机种子
        self.epoch += 1

        return iter(indices)

    def __len__(self) -> int:
        """返回每个 epoch 的批次数目（对于当前 rank）。"""
        return self.num_batches_per_replica

    def set_epoch(self, epoch: int) -> None:
        """
        在分布式训练中，通常在每个 epoch 开始前调用此方法，以确保
        所有进程使用相同的随机顺序。
        """
        self.epoch = epoch


class FixedLengthBatchSampler(Sampler[List[int]]):
    """
    一个根据样本长度进行批次采样的 Sampler，使用固定的批次大小。

    它首先将数据源中的样本按长度分组，然后为每个长度组创建批次。
    同一个批次内的所有样本长度都相同，从而无需 padding。

    与可变大小版本不同，此 Sampler 对所有长度组使用相同的 `batch_size`。
    它还提供一个 `drop_last` 选项来处理每个长度组中最后不完整的批次。

    同时，它完整地支持 PyTorch 的分布式数据并行（DDP）。
    """

    def __init__(self,
                 data_source,
                 batch_size: int,
                 drop_last: bool = False,  # 新增参数
                 shuffle: bool = True,
                 num_replicas: int = None,
                 rank: int = None,
                 seed: int = 0):
        """
        Args:
            data_source (Dataset): 数据集对象，需要能通过 `data_source['seq_len']` 获取长度列表。
            batch_size (int): 每个批次的固定大小。
            drop_last (bool): 如果为 True，则会丢弃每个长度组中最后一个不完整的批次。默认为 False。
            shuffle (bool, optional): 是否在每个 epoch 开始时打乱数据。默认为 True。
            num_replicas (int, optional): 分布式训练中的进程数。如果为 None，则从环境中获取。
            rank (int, optional): 当前进程在分布式训练中的排名。如果为 None，则从环境中获取。
            seed (int, optional): 用于打乱顺序的随机种子。
        """
        if num_replicas is None:
            if not dist.is_available() or not dist.is_initialized():
                num_replicas = 1
            else:
                num_replicas = dist.get_world_size()

        if rank is None:
            if not dist.is_available() or not dist.is_initialized():
                rank = 0
            else:
                rank = dist.get_rank()

        if rank >= num_replicas or rank < 0:
            raise ValueError(f"Invalid rank {rank}, rank should be in the interval [0, {num_replicas - 1}]")

        self.data_source = data_source
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.shuffle = shuffle
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0

        self.length_to_indices = self._group_by_length()
        self.batches = self._generate_batches()

        self.num_samples = len(self.batches)
        self.total_size = self.num_samples
        if self.num_replicas > 1:
            num_padding = (self.num_replicas - (self.num_samples % self.num_replicas)) % self.num_replicas
            self.batches += self.batches[:num_padding]
            self.total_size = len(self.batches)

        self.num_batches_per_replica = self.total_size // self.num_replicas

    def _group_by_length(self) -> defaultdict[int, List[int]]:
        """将数据集索引按序列长度分组。"""
        length_to_indices = defaultdict(list)
        for idx, length in enumerate(self.data_source['seq_len']):
            length_to_indices[length].append(idx)
        return length_to_indices

    def _generate_batches(self) -> List[List[int]]:
        """根据长度分组生成所有批次的索引列表。"""
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)

        batches = []

        length_groups = list(self.length_to_indices.items())
        if self.shuffle:
            indices = torch.randperm(len(length_groups), generator=g).tolist()
            length_groups = [length_groups[i] for i in indices]

        for rec_len, indices in length_groups:
            if self.shuffle:
                sub_indices = torch.randperm(len(indices), generator=g).tolist()
                indices = [indices[i] for i in sub_indices]

            # [MODIFIED] 使用固定的 batch_size
            for i in range(0, len(indices), self.batch_size):
                batch_tmp = indices[i: i + self.batch_size]

                # [MODIFIED] 应用 drop_last 逻辑
                if self.drop_last and len(batch_tmp) < self.batch_size:
                    # 如果是最后一个不完整的批次，并且设置了 drop_last=True，则跳过
                    continue

                batches.append(batch_tmp)

        if self.shuffle:
            final_indices = torch.randperm(len(batches), generator=g).tolist()
            batches = [batches[i] for i in final_indices]

        return batches

    def __iter__(self) -> Iterator[List[int]]:
        """返回一个批次索引列表的迭代器。"""
        if self.shuffle:
            # 在每个 epoch 开始时重新生成和打乱批次
            self.batches = self._generate_batches()
            # 重新进行分布式填充
            num_padding = (self.num_replicas - (len(self.batches) % self.num_replicas)) % self.num_replicas
            self.batches += self.batches[:num_padding]
            self.total_size = len(self.batches)
            self.num_batches_per_replica = self.total_size // self.num_replicas

        offset = self.rank * self.num_batches_per_replica
        indices = self.batches[offset: offset + self.num_batches_per_replica]

        self.epoch += 1
        return iter(indices)

    def __len__(self) -> int:
        """返回每个 epoch 的批次数目（对于当前 rank）。"""
        return self.num_batches_per_replica

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch



def dataset_creation(dataset_class, dataset_cfg):
    train_dataset = dataset_class(
        dataset_cfg=dataset_cfg,
        is_training=True,
    )
    val_dataset = dataset_class(
        dataset_cfg=dataset_cfg,
        is_training=False,
    )
    return train_dataset, val_dataset



class BinderDataModule(pl.LightningDataModule):

    def __init__(self, data_cfg, train_dataset, val_dataset, predict_dataset=None):
        super().__init__()
        self.data_cfg = data_cfg
        self.dataloader_cfg = data_cfg.dataloader_cfg
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.predict_dataset = predict_dataset


    def train_dataloader(self, rank=None, num_replicas=None):
        num_workers = self.dataloader_cfg.num_workers
        batch_sampler = LengthBatchSampler2(
            data_source=self.train_dataset.csv,
            max_batch_size=self.dataloader_cfg.max_batch_size,
            max_num_res_squared=self.dataloader_cfg.max_num_res_squared,
            shuffle=True,
        )

        # batch_sampler = FixedLengthBatchSampler(
        #     data_source=self.train_dataset.csv,
        #     batch_size=8,
        # )

        return DataLoader(
            self.train_dataset,
            batch_sampler=batch_sampler,
            # batch_size=6,
            # shuffle=True,
            collate_fn=PaddingCollate(),
            num_workers=num_workers,
            prefetch_factor=None if num_workers == 0 else self.dataloader_cfg.prefetch_factor,
            pin_memory=True,
            persistent_workers=False if num_workers > 0 else False,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            sampler=DistributedSampler(self.val_dataset),
            collate_fn=PaddingCollate(),
            num_workers=2,
            prefetch_factor=2,
            persistent_workers=True,
            pin_memory=True,
        )

    def predict_dataloader(self):
        num_workers = self.dataloader_cfg.num_workers

        return DataLoader(
            self.predict_dataset,
            sampler=DistributedSampler(self.predict_dataset),
            collate_fn=PaddingCollate(),
            num_workers=num_workers,
            prefetch_factor=None if num_workers == 0 else self.dataloader_cfg.prefetch_factor,
            pin_memory=True,
            persistent_workers=True if num_workers > 0 else False,
        )

    # def




# 按照lightning方式写一个DataModule


class DotDict(dict):
    def __getattr__(self, attr):
        return self.get(attr)

    def __setattr__(self, key, value):
        self[key] = value

    def __delattr__(self, key):
        del self[key]



class PaddingCollate(object):

    def __init__(self, pad_value=0):
        self.pad_value = pad_value


    @staticmethod
    def _pad_last(x, n, value):
        if isinstance(x, torch.Tensor):
            assert x.size(0) <= n
            if x.size(0) == n:
                return x
            pad_size = [n - x.size(0)] + list(x.shape[1:])
            pad = torch.full(pad_size, fill_value=value, dtype=x.dtype, device=x.device)
            return torch.cat([x, pad], dim=0)
        elif isinstance(x, list):
            pad = [value] * (n - len(x))
            return x + pad
        return x


    @staticmethod
    def _get_pad_mask(l, n):
        return torch.cat([torch.ones([l], dtype=torch.bool), torch.zeros([n - l], dtype=torch.bool)], dim=0)


    @staticmethod
    def _get_common_keys(list_of_dict):
        keys = set(list_of_dict[0].keys())
        return keys


    def _get_pad_value(self, key):
        # if key == 'sidechain_graph':
        #     return HeteroData()
        return self.pad_value


    def __call__(self, data_list):
        keys = self._get_common_keys(data_list)

        self.no_padding_key = ['length_all', 'length_binder', 'length_receptor', 'path_basename']

        # receptor_surfs = []
        # for data in data_list:
        #     sidechain_graph = data['sidechain_graph']
        #     # new_graph = self.convert_data_structure(surf_graph)
        #     receptor_surfs.append(sidechain_graph)
        #
        # receptor_surfs = Batch.from_data_list(receptor_surfs)

        # keys.remove('sidechain_graph')

        max_length = max([data['fixed_mask'].size(0) for data in data_list])

        data_list_padded = []

        for data in data_list:
            data_padded = {k: self._pad_last(v, max_length, value=self._get_pad_value(k)) if k not in self.no_padding_key else v for k, v in data.items() if k in keys}  # 去部分
            data_padded['res_mask'] = (self._get_pad_mask(data['fixed_mask'].size(0), max_length))
            data_list_padded.append(data_padded)

        return default_collate(data_list_padded)



class PaddingCollate1(object):

    def __init__(self, pad_value=0):
        self.pad_value = pad_value


    @staticmethod
    def _pad_last(x, n, value):
        if isinstance(x, torch.Tensor):
            assert x.size(0) <= n
            if x.size(0) == n:
                return x
            pad_size = [n - x.size(0)] + list(x.shape[1:])
            pad = torch.full(pad_size, fill_value=value, dtype=x.dtype, device=x.device)
            return torch.cat([x, pad], dim=0)
        elif isinstance(x, list):
            pad = [value] * (n - len(x))
            return x + pad
        return x


    @staticmethod
    def _get_pad_mask(l, n):
        return torch.cat([torch.ones([l], dtype=torch.bool), torch.zeros([n - l], dtype=torch.bool)], dim=0)


    @staticmethod
    def _get_common_keys(list_of_dict):
        keys = set(list_of_dict[0].keys())
        return keys


    @staticmethod
    def convert_data_structure(data):
        edge_types_to_remove = []
        for edge_type in data.edge_types:
            # if isinstance(edge_type, str):
            #     s = edge_type.strip('()')
            #     parts = s.split(', ')
            new_edge_type = ('receptor', 'inter', 'surface')
            data[new_edge_type] = data[edge_type]
            edge_types_to_remove.append(edge_type)

        for et in edge_types_to_remove:
            del data[et]

        return data


    def _get_pad_value(self, key):
        if key == 'surf_graph':
            return HeteroData()
        return self.pad_value


    def __call__(self, data_list):
        keys = self._get_common_keys(data_list)

        self.no_padding_key = ['length_all', 'length_binder', 'length_receptor', 'path_basename']

        # receptor_surfs = []
        # for data in data_list:
        #     surf_graph = data['surf_graph']
        #     # new_graph = self.convert_data_structure(surf_graph)
        #     receptor_surfs.append(surf_graph)

        # receptor_surfs = Batch.from_data_list(receptor_surfs)

        # keys.remove('surf_graph')

        max_length = max([data['fixed_mask'].size(0) for data in data_list])

        data_list_padded = []

        for data in data_list:
            data_padded = {k: self._pad_last(v, max_length, value=self._get_pad_value(k)) if k not in self.no_padding_key else v for k, v in data.items() if k in keys}  # 去部分
            data_padded['res_mask'] = (self._get_pad_mask(data['fixed_mask'].size(0), max_length))
            data_list_padded.append(data_padded)

        return default_collate(data_list_padded)


        # for key in keys:
        #     key_list = [data[key] for data in data_list]



        # for key in keys:
        #     if key == 'surf_graph':
        #
        #
        #         batch[key] = Batch.from_data_list([data[key] for data in data_list])
        #     else:
        #         batch[key] = self._pad_last([data[key] for data in data_list], n=len(data_list), value=self._get_pad_value(key))

        # return batch


    # 只需要处理 graph  其余的氨基酸长度一致情况下不需要padding
