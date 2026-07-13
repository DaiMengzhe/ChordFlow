import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import knn_graph
import torch_geometric.transforms as T

# --- 常量定义 (模拟 AlphaFold 的 residue_constants) ---

# 37种原子在标准氨基酸中的存在掩码 (20种氨基酸 + 1种未知)
# 索引 0-4: N, CA, C, O, CB
# 主链原子是 N, CA, C, O。这里我们把 CB 也看作侧链的起点。
# 侧链原子掩码 (不包括 N, CA, C, O)



ressymb_to_resindex = {
    'A': 0, 'C': 1, 'D': 2, 'E': 3, 'F': 4, 'G': 5, 'H': 6, 'I': 7,
    'K': 8, 'L': 9, 'M': 10,
    'N': 11, 'P': 12, 'Q': 13, 'R': 14, 'S': 15, 'T': 16, 'V': 17,
    'W': 18, 'Y': 19, 'X': 20,
}

resindex_to_ressymb = {
    0: 'A', 1: 'C', 2: 'D', 3: 'E', 4: 'F', 5: 'G', 6: 'H', 7: 'I',
    8: 'K', 9: 'L', 10: 'M',
    11: 'N', 12: 'P', 13: 'Q', 14: 'R', 15: 'S', 16: 'T', 17: 'V',
    18: 'W', 19: 'Y', 20: 'X',
}

prot_letter_to_token = {
    "A": "ALA",
    "R": "ARG",
    "N": "ASN",
    "D": "ASP",
    "C": "CYS",
    "E": "GLU",
    "Q": "GLN",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "L": "LEU",
    "K": "LYS",
    "M": "MET",
    "F": "PHE",
    "P": "PRO",
    "S": "SER",
    "T": "THR",
    "W": "TRP",
    "Y": "TYR",
    "V": "VAL",
    "X": "UNK",
    "J": "UNK",
    "B": "UNK",
    "Z": "UNK",
    "O": "UNK",
    "U": "UNK",
    "-": "-",
}




SIDECHAIN_ATOM_MASK = torch.tensor([


    # N CA C CB O
    [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
    [0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0],
    [0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
], dtype=torch.bool)

# 将 atom37 索引映射到原子类型 (C, N, O, S)
# 0:C, 1:N, 2:O, 3:S, 4:Other
# 这个映射是简化的，实际应用中可以更精细
ref_atoms = {
    "PAD": [],
    "UNK": ["N", "CA", "C", "O", "CB"],
    "-": [],
    "ALA": ["N", "CA", "C", "O", "CB"],
    "ARG": ["N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"],
    "ASN": ["N", "CA", "C", "O", "CB", "CG", "OD1", "ND2"],
    "ASP": ["N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"],
    "CYS": ["N", "CA", "C", "O", "CB", "SG"],
    "GLN": ["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"],
    "GLU": ["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"],
    "GLY": ["N", "CA", "C", "O"],
    "HIS": ["N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2"],
    "ILE": ["N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1"],
    "LEU": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"],
    "LYS": ["N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"],
    "MET": ["N", "CA", "C", "O", "CB", "CG", "SD", "CE"],
    "PHE": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "PRO": ["N", "CA", "C", "O", "CB", "CG", "CD"],
    "SER": ["N", "CA", "C", "O", "CB", "OG"],
    "THR": ["N", "CA", "C", "O", "CB", "OG1", "CG2"],
    "TRP": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"],  # noqa: E501
    "TYR": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"],
    "VAL": ["N", "CA", "C", "O", "CB", "CG1", "CG2"],
}

atom37_types = [
    'N', 'CA', 'C', 'CB', 'O', 'CG', 'CG1', 'CG2', 'OG', 'OG1', 'SG', 'CD',
    'CD1', 'CD2', 'ND1', 'ND2', 'OD1', 'OD2', 'SD', 'CE', 'CE1', 'CE2', 'CE3',
    'NE', 'NE1', 'NE2', 'OE1', 'OE2', 'CH2', 'NH1', 'NH2', 'OH', 'CZ', 'CZ2',
    'CZ3', 'NZ', 'OXT'
]

atoms37_num_2_index = {
    'N': 0, 'CA': 1, 'C': 2, 'CB': 3, 'O': 4, 'CG': 5, 'CG1': 6, 'CG2': 7,
    'OG': 8, 'OG1': 9, 'SG': 10, 'CD': 11, 'CD1': 12, 'CD2': 13,
    'ND1': 14, 'ND2': 15, 'OD1': 16, 'OD2': 17, 'SD': 18, 'CE': 19,
    'CE1': 20, 'CE2': 21, 'CE3': 22, 'NE': 23, 'NE1': 24, 'NE2': 25,
    'OE1': 26, 'OE2': 27, 'CH2': 28, 'NH1': 29, 'NH2': 30, 'OH': 31,
    'CZ': 32, 'CZ2': 33, 'CZ3': 34, 'NZ': 35, 'OXT': 36
}

# atom37为一个列表，目的是根据ref_atoms，找到对应存在的原子索引
RES_SIDECHAIN_ATOM_MASK = {
    "ALA": [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "ARG": [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0],
    "ASP": [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "ASN": [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "CYS": [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "GLN": [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "GLU": [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "GLY": [1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "HIS": [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "ILE": [1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "LEU": [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "LYS": [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
    "MET": [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "PHE": [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
    "PRO": [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "SER": [1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "THR": [1, 1, 1, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "TRP": [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0],
    "TYR": [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0 ,0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0 ,1, 1, 0, 0, 0, 0],
    "VAL": [1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
}

RES_SIDECHAIN_ATOM_MASK_BB = torch.tensor([
    [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
    [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0],
    [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
], dtype=torch.bool)

RESTYPE_1_TO_3 = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS',
    'Q': 'GLN', 'E': 'GLU', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
    'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO',
    'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL',
    'X': 'UNK'
}

RESTYPE_3_TO_1 = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
    'UNK': 'X'
}
restypes = [
    'A', 'R', 'N', 'D', 'C', 'Q', 'E', 'G', 'H', 'I', 'L', 'K', 'M', 'F', 'P',
    'S', 'T', 'W', 'Y', 'V'
]
restype_order = {
    'A': 0, 'C': 4, 'D': 3, 'E': 6, 'F': 13, 'G': 7, 'H': 8, 'I': 9, 'K': 11, 'L': 10, 'M': 12,
    'N': 2, 'P': 14, 'Q': 5, 'R': 1, 'S': 15, 'T': 16, 'V': 19, 'W': 17, 'Y': 18
}

ATOM_TYPE_MAPPING = torch.tensor([
    1, 0, 0, 0, 2, 0, 0, 0, 2, 2, 3, 0, 0, 0, 1, 1, 2, 2, 3, 0, 0, 0, 0, 1, 1, 1, 2, 2, 0, 1, 1, 2, 0, 0, 0, 1, 2
], dtype=torch.long)
NUM_ATOM_TYPES = 4

pro_res_acidic_charged_table = ['D', 'E']
pro_res_basic_charged_table = ['H', 'K', 'R']
pro_res_polar_neutral_table = ['A', 'C', 'F', 'I', 'L', 'M', 'N', 'P', 'Q', 'S', 'T', 'W', 'Y', 'G', 'V']


hydrophobic_residues = ['A', 'V', 'I', 'L', 'M', 'F', 'W',  'P', 'G']
hydrophilic_residues = ['R', 'K', 'D', 'E', 'Q', 'N', 'H', 'S', 'T', 'C', 'Y']

pro_res_acidic_charged_num = [3, 6]
pro_res_basic_charged_num = [8, 11, 12]
pro_res_neutral_num = [0, 4, 9, 10, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]

hydrophobic_residues_num = [0, 19, 9, 10, 12, 13, 17, 14, 7]
hydrophilic_residues_num = [1, 11, 3, 6, 5, 2, 8, 15, 16, 4, 18]
"""
氨基酸的R基团不带电荷或极性极微弱的属于非极性中性氨基酸，如：甘氨酸、丙氨酸、缬氨酸、亮氨酸、异亮氨酸、蛋氨酸、苯丙氨酸、色氨酸、脯氨酸。它们的R基团具有疏水性。

氨基酸的R基团带电荷或有极性的属于极性氨基酸，它们又可分为：

(1)极性中性氨基酸：R基团有极性，但不解离，或仅极弱地解离，它们的R基团有亲水性。如：丝氨酸、苏氨酸、半胱氨酸、酪氨酸、谷氨酰胺、天门冬酰胺。

(2)酸性氨基酸：R基团有极性，且解离，在中性溶液中显酸性，亲水性强。如天门冬氨酸、谷氨酸。

(3)碱性氨基酸：R基团有极性，且解离，在中性溶液中显碱性，亲水性强。如组氨酸、赖氨酸、精氨酸。
"""
# res_no_polar_neutral = ["G", "A", "V", "L", "I", "M", "F", "W", "P"]
# res_polar_neutarl = ["S", "T", "C", "Y", "N", "Q"]
# res_polar_acidic = ["D", "E"]
# res_polar_basic = ["H", "K", "R"]

res_groups = {
    "no_polar_neutral": ["G", "A", "V", "L", "I", "M", "F", "W", "P"],
    "polar_neutral": ["S", "T", "C", "Y", "N", "Q"],
    "polar_acidic": ["D", "E"],
    "polar_basic": ["H", "K", "R"]
}
"""
restype_order = {
    'A': 0, 'C': 4, 'D': 3, 'E': 6, 'F': 13, 'G': 7, 'H': 8, 'I': 9, 'K': 11, 'L': 10, 'M': 12,
    'N': 2, 'P': 14, 'Q': 5, 'R': 1, 'S': 15, 'T': 16, 'V': 19, 'W': 17, 'Y': 18
}"""

res_group_num = {
    "no_polar_neutral": [7, 0, 19, 10, 9, 12, 13, 17, 14],
    "polar_neutral": [15, 16, 4, 18, 2, 5],
    "polar_acidic": [3, 6],
    "polar_basic": [8, 11, 1],
}
polarity_map = {
    'non_polar': [1, 0],
    'polar':     [0, 1]
}
charge_map = {
    'acidic':  [1, 0, 0],
    'neutral': [0, 1, 0],
    'basic':   [0, 0, 1]
}
aa_to_concatenated_onehot = {}

for aa in res_groups["no_polar_neutral"]:
    aa_to_concatenated_onehot[aa] = polarity_map['non_polar'] + charge_map['neutral']
for aa in res_groups["polar_neutral"]:
    aa_to_concatenated_onehot[aa] = polarity_map['polar'] + charge_map['neutral']
for aa in res_groups["polar_acidic"]:
    aa_to_concatenated_onehot[aa] = polarity_map['polar'] + charge_map['acidic']
for aa in res_groups["polar_basic"]:
    aa_to_concatenated_onehot[aa] = polarity_map['polar'] + charge_map['basic']
# hd_residues =
# 按照restype_order对aa_to_concatenated_onehot的值进行排序，变成一个张量
sorted_keys = sorted(restype_order.keys(), key=lambda x: restype_order[x])
aa_to_concatenated_onehot_tensor = [aa_to_concatenated_onehot[aa] for aa in sorted_keys]








def create_sidechain_graph_from_atom37(
        atom37_tensor: torch.Tensor,
        aatype_tensor: torch.Tensor,
        torsion_angle: torch.Tensor,
        atom_exists_mask: torch.Tensor = None,
        k_neighbors: int = 8,
        with_bb: bool = True,
) -> HeteroData:
    """

    Returns:
        torch_geometric.data.HeteroData: 一个异构图数据对象，包含:
            - residue 节点:
                - x: 残基特征 (aatype + torsion_angles)
                - pos: C-alpha 原子坐标
            - atom 节点:
                - x: 侧链原子特征 (原子类型)
                - pos: 侧链原子坐标
            - 三种类型的边: ('atom', 'to', 'atom'), ('residue', 'to', 'residue'),
                           ('atom', 'belongs_to', 'residue')
    """
    if atom37_tensor.dim() != 3 or atom37_tensor.shape[1:] != (37, 3):
        raise ValueError("`atom37_tensor` shape must be (num_residues, 37, 3)")
    if torsion_angle.dim() < 2 or torsion_angle.shape[0] != atom37_tensor.shape[0]:
        raise ValueError("`torsion_angle` shape mismatch with `atom37_tensor`")

    num_residues = atom37_tensor.shape[0]
    device = atom37_tensor.device

    # 物理存在掩码：原子坐标不为0
    # atom_exists_mask = atom37_tensor.abs().sum(dim=-1) > 1e-6

    # 根据 aatype 获取每个残基的侧链原子定义掩码
    # shape: (num_residues, 37)
    if with_bb:
        sidechain_definition_mask = RES_SIDECHAIN_ATOM_MASK_BB.to(device)[aatype_tensor]
    else:
        sidechain_definition_mask = SIDECHAIN_ATOM_MASK.to(device)[aatype_tensor]

    # 最终的侧链原子掩码：必须在定义中存在，且在物理上也存在
    final_sidechain_mask = sidechain_definition_mask & atom_exists_mask.bool()

    # shape: (num_total_sidechain_atoms, 3)
    sidechain_pos = atom37_tensor[final_sidechain_mask]

    # shape: (num_residues, 3)
    residue_pos_ca = atom37_tensor[:, 1, :]

    # 创建从 atom 到 residue 的映射关系
    # 这个张量记录了每个侧链原子属于哪个残基
    residue_indices = torch.arange(num_residues, device=device)
    # shape: (num_total_sidechain_atoms,)
    atom_to_residue_map = residue_indices.unsqueeze(1).expand(-1, 37)[final_sidechain_mask]

    # `residue` 节点特征
    # aatype one-hot编码
    # aatype_one_hot = F.one_hot(aatype_tensor, num_classes=21).float()

    # 将扭转角展平
    torsion_features = torsion_angle.reshape(num_residues, -1)
    # 增加其他特征，如氨基酸疏水还是亲水，氨基酸侧链是酸性还是碱性
    hydrophobic_mask = (aatype_tensor.unsqueeze(-1) == torch.tensor(hydrophobic_residues_num, device=device)).any(dim=-1)
    # hydrophilic_mask = (aatype_tensor.unsqueeze(-1) == torch.tensor(hydrophilic_residues_num, device=device)).any(dim=-1)
    labels = torch.zeros_like(aatype_tensor, dtype=torch.long)
    h_labels = torch.where(hydrophobic_mask, torch.tensor(1, device=device), labels)


    # one hot 编码h_labels
    h_labels_one_hot = F.one_hot(h_labels.long(), num_classes=2).float()
    encoded_aa_feats_concatenated = torch.tensor(aa_to_concatenated_onehot_tensor, device=device)[aatype_tensor]
    aa_feats_encoded = encoded_aa_feats_concatenated.float()

    # 将所有特征合并
    x_residue = torch.cat([
        aatype_tensor.unsqueeze(-1).float(),  # aatype one-hot
        torsion_features,
        h_labels_one_hot,
        aa_feats_encoded,
        residue_pos_ca,
    ], dim=-1)


    # `atom` 节点特征
    # 获取每个侧链原子的 atom37 索引
    atom_indices_37 = torch.arange(37, device=device).unsqueeze(0).expand(num_residues, -1)
    sidechain_atom_indices = atom_indices_37[final_sidechain_mask]
    atom37_one_hot = F.one_hot(sidechain_atom_indices, num_classes=37).float()
    # 映射到原子类型 (C, N, O, S)
    sidechain_atom_types = ATOM_TYPE_MAPPING.to(device)[sidechain_atom_indices]
    x_atom = F.one_hot(sidechain_atom_types, num_classes=NUM_ATOM_TYPES).float()
    x_atom = torch.cat([x_atom, atom37_one_hot, sidechain_pos], dim=-1)

    # 初始化 HeteroData 对象
    data = HeteroData()
    data['residue'].x = x_residue.float()
    # data['residue'].pos = residue_pos_ca
    data['atom'].x = x_atom.float()
    # data['atom'].pos = sidechain_pos

    if sidechain_pos.shape[0] > 0:  # 仅当存在侧链原子时计算
        edge_index_atom_atom = knn_graph(sidechain_pos, k=k_neighbors, flow='source_to_target')
        data['atom', 'knn_interacts_with', 'atom'].edge_index = edge_index_atom_atom

    # b. 残基-残基边 (residue-to-residue)
    # 基于 C-alpha 距离的 k-NN
    edge_index_residue_residue = knn_graph(residue_pos_ca, k=k_neighbors, flow='source_to_target')
    data['residue', 'knn_interacts_with', 'residue'].edge_index = edge_index_residue_residue

    # c. 原子-残基边 (atom-belongs_to-residue)
    # 这是层次化的连接
    atom_node_indices = torch.arange(sidechain_pos.shape[0], device=device)
    edge_index_atom_to_residue = torch.stack([atom_node_indices, atom_to_residue_map], dim=0)
    data['atom', 'belongs_to', 'residue'].edge_index = edge_index_atom_to_residue

    data = T.ToUndirected()(data)


    return data



def create_sidechain_graph_from_atom37_ori(
        atom37_tensor: torch.Tensor,
        aatype_tensor: torch.Tensor,
        torsion_angle: torch.Tensor,
        # atom_exists_mask: torch.Tensor = None,
        k_neighbors: int = 8,
        with_bb: bool = True,
) -> HeteroData:
    """

    Returns:
        torch_geometric.data.HeteroData: 一个异构图数据对象，包含:
            - residue 节点:
                - x: 残基特征 (aatype + torsion_angles)
                - pos: C-alpha 原子坐标
            - atom 节点:
                - x: 侧链原子特征 (原子类型)
                - pos: 侧链原子坐标
            - 三种类型的边: ('atom', 'to', 'atom'), ('residue', 'to', 'residue'),
                           ('atom', 'belongs_to', 'residue')
    """
    if atom37_tensor.dim() != 3 or atom37_tensor.shape[1:] != (37, 3):
        raise ValueError("`atom37_tensor` shape must be (num_residues, 37, 3)")
    if torsion_angle.dim() < 2 or torsion_angle.shape[0] != atom37_tensor.shape[0]:
        raise ValueError("`torsion_angle` shape mismatch with `atom37_tensor`")

    num_residues = atom37_tensor.shape[0]
    device = atom37_tensor.device

    # 物理存在掩码：原子坐标不为0
    atom_exists_mask = atom37_tensor.abs().sum(dim=-1) > 1e-6

    # 根据 aatype 获取每个残基的侧链原子定义掩码
    # shape: (num_residues, 37)
    if with_bb:
        sidechain_definition_mask = RES_SIDECHAIN_ATOM_MASK_BB.to(device)[aatype_tensor]
    else:
        sidechain_definition_mask = SIDECHAIN_ATOM_MASK.to(device)[aatype_tensor]

    # 最终的侧链原子掩码：必须在定义中存在，且在物理上也存在
    final_sidechain_mask = sidechain_definition_mask & atom_exists_mask

    # shape: (num_total_sidechain_atoms, 3)
    sidechain_pos = atom37_tensor[final_sidechain_mask]

    # shape: (num_residues, 3)
    residue_pos_ca = atom37_tensor[:, 1, :]

    # 创建从 atom 到 residue 的映射关系
    # 这个张量记录了每个侧链原子属于哪个残基
    residue_indices = torch.arange(num_residues, device=device)
    # shape: (num_total_sidechain_atoms,)
    atom_to_residue_map = residue_indices.unsqueeze(1).expand(-1, 37)[final_sidechain_mask]

    # `residue` 节点特征
    # aatype one-hot编码
    # aatype_one_hot = F.one_hot(aatype_tensor, num_classes=21).float()
    # 将扭转角展平
    torsion_features = torsion_angle.reshape(num_residues, -1)
    # 增加其他特征，如氨基酸疏水还是亲水，氨基酸侧链是酸性还是碱性
    hydrophobic_mask = (aatype_tensor.unsqueeze(-1) == torch.tensor(hydrophobic_residues_num, device=device)).any(dim=-1)
    # hydrophilic_mask = (aatype_tensor.unsqueeze(-1) == torch.tensor(hydrophilic_residues_num, device=device)).any(dim=-1)
    labels = torch.zeros_like(aatype_tensor, dtype=torch.long)
    h_labels = torch.where(hydrophobic_mask, torch.tensor(1, device=device), labels)


    # one hot 编码h_labels
    h_labels_one_hot = F.one_hot(h_labels.long(), num_classes=2).float()
    encoded_aa_feats_concatenated = torch.tensor(aa_to_concatenated_onehot_tensor, device=device)[aatype_tensor]
    aa_feats_encoded = encoded_aa_feats_concatenated.float()

    # 将所有特征合并
    x_residue = torch.cat([
        aatype_tensor.unsqueeze(-1).float(),  # aatype one-hot
        torsion_features,
        h_labels_one_hot,
        aa_feats_encoded,
        residue_pos_ca,
    ], dim=-1)


    # `atom` 节点特征
    # 获取每个侧链原子的 atom37 索引
    atom_indices_37 = torch.arange(37, device=device).unsqueeze(0).expand(num_residues, -1)
    sidechain_atom_indices = atom_indices_37[final_sidechain_mask]
    atom37_one_hot = F.one_hot(sidechain_atom_indices, num_classes=37).float()
    # 映射到原子类型 (C, N, O, S)
    sidechain_atom_types = ATOM_TYPE_MAPPING.to(device)[sidechain_atom_indices]
    x_atom = F.one_hot(sidechain_atom_types, num_classes=NUM_ATOM_TYPES).float()
    x_atom = torch.cat([x_atom, atom37_one_hot, sidechain_pos], dim=-1)

    # 初始化 HeteroData 对象
    data = HeteroData()
    data['residue'].x = x_residue
    # data['residue'].pos = residue_pos_ca
    data['atom'].x = x_atom
    # data['atom'].pos = sidechain_pos

    if sidechain_pos.shape[0] > 0:  # 仅当存在侧链原子时计算
        edge_index_atom_atom = knn_graph(sidechain_pos, k=k_neighbors, flow='source_to_target')
        data['atom', 'knn_interacts_with', 'atom'].edge_index = edge_index_atom_atom

    # b. 残基-残基边 (residue-to-residue)
    # 基于 C-alpha 距离的 k-NN
    edge_index_residue_residue = knn_graph(residue_pos_ca, k=k_neighbors, flow='source_to_target')
    data['residue', 'knn_interacts_with', 'residue'].edge_index = edge_index_residue_residue

    # c. 原子-残基边 (atom-belongs_to-residue)
    # 这是层次化的连接
    atom_node_indices = torch.arange(sidechain_pos.shape[0], device=device)
    edge_index_atom_to_residue = torch.stack([atom_node_indices, atom_to_residue_map], dim=0)
    data['atom', 'belongs_to', 'residue'].edge_index = edge_index_atom_to_residue

    data = T.ToUndirected()(data)


    return data
