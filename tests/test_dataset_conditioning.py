import pickle

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from data.BinderDataset import BaseDataset


def test_training_row_needs_no_secondary_structure_or_surface_files(tmp_path):
    feature_path = tmp_path / 'complex.pkl'
    embedding_path = tmp_path / 'embedding.pkl'

    translations = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [20.0, 0.0, 0.0],
        ]
    )
    features = {
        'trans_1': translations,
        'rotmats_1': torch.eye(3).repeat(5, 1, 1),
        'atom_positions': torch.zeros(5, 37, 3),
        'residue_idx': torch.arange(5),
        'aatype_1': torch.zeros(5, dtype=torch.long),
        'res_mask': torch.ones(5),
        'length_all': 5,
        'length_binder': 1,
        'length_receptor': 4,
    }
    with feature_path.open('wb') as handle:
        pickle.dump(features, handle)
    with embedding_path.open('wb') as handle:
        pickle.dump(np.zeros((3, 2560), dtype=np.float32), handle)

    dataset = BaseDataset.__new__(BaseDataset)
    dataset._dataset_cfg = OmegaConf.create(
        {
            'hotspot_distance_threshold': 2.0,
            'max_hotspots': 8,
        }
    )
    dataset._cache = {}

    processed = dataset.process_csv_row(
        pd.Series(
            {
                'combined_path': str(feature_path),
                'embedding_path': str(embedding_path),
                'seq_len': 5,
            }
        )
    )

    assert 'ss_type' not in processed
    assert processed['hotspots'].tolist() == [1, 0, 0, 0, 0]
