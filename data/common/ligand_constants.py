






bond_features_list = {
    'bond_type': ['SINGLE', 'DOUBLE', 'TRIPLE', 'AROMATIC', 'misc'],
    'bond_stereo': ['STEREONONE', 'STEREOZ', 'STEREOE', 'STEREOCIS', 'STEREOTRANS', 'STEREOANY'],
    'is_conjugated': [False, True]
}



atom_features_list = {
    'atomic_num': list(range(1, 32)) + ['misc'],  # stop at tungsten
    'chirality': ['CHI_UNSPECIFIED', 'CHI_TETRAHEDRAL_CW', 'CHI_TETRAHEDRAL_CCW', 'CHI_OTHER'],
    'degree': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 'misc'],
    'numring': [0, 1, 2, 3, 4, 5, 6, 'misc'],
    'implicit_valence': [0, 1, 2, 3, 4, 5, 6, 'misc'],
    'formal_charge': [-7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 'misc'],
    # 'numH': [0, 1, 2, 3, 4, 5, 6, 7, 8, 'misc'],
    'numH': [0, 1, 2, 3, 4, 'misc'],
    'number_radical_e': [0, 1, 2, 3, 4, 'misc'],
    'hybridization': ['SP', 'SP2', 'SP3', 'SP3D', 'SP3D2', 'misc'],
    'is_aromatic': [False, True],
    'is_in_ring3': [False, True],
    'is_in_ring4': [False, True],
    'is_in_ring5': [False, True],
    'is_in_ring6': [False, True],
    'is_in_ring7': [False, True],
    'is_in_ring8': [False, True],
    'residues': ['ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
                 'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL',
                 'A', 'C', 'G', 'I', 'U', 'DA', 'DC', 'DG', 'DI', 'DU', 'N',
                 'SEC', 'PYL', 'ASX', 'GLX', 'UNK',
                 'HIP', 'HIE', 'TPO', 'HID', 'LEV', 'MEU',
                 'PTR', 'GLV', 'CYT', 'SEP', 'HIZ', 'CYM', 'GLM', 'ASQ', 'TYS', 'CYX', 'GLZ', 'misc'],
    'residues_canonical': ['ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
                           'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL', 'misc'],
    'residues_canonical_1letter': ['A', 'R', 'N', 'D', 'C', 'Q', 'E', 'G', 'H', 'I', 'L', 'K', 'M', 'F', 'P', 'S', 'T',
                                   'W', 'Y', 'V'],
    'atom_types': ['C', 'C*', 'CA', 'CB', 'CD', 'CD1', 'CD2', 'CE', 'CE1', 'CE2', 'CE3', 'CG', 'CG1',
                   'CG2', 'CH', 'CH2', 'CZ', 'CZ2', 'CZ3', 'N', 'N*', 'ND', 'ND1', 'ND2', 'NE', 'NE1',
                   'NE2', 'NH', 'NH1', 'NH2', 'NZ', 'O', 'O*', 'OD', 'OD1', 'OD2', 'OE', 'OE1', 'OE2',
                   'OG', 'OG1', 'OH', 'OX', 'OXT', 'S*', 'SD', 'SG', 'misc']
}




bond_features_list = {
    'bond_type': ['SINGLE', 'DOUBLE', 'TRIPLE', 'AROMATIC', 'misc'],
    'bond_stereo': ['STEREONONE', 'STEREOZ', 'STEREOE', 'STEREOCIS', 'STEREOTRANS', 'STEREOANY'],
    'is_conjugated': [False, True]
}
