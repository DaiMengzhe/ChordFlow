from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from chordflow_inference_batch import InferenceRunner, main_loop


def test_inverse_design_pads_receptor_embedding_for_binder():
    runner = InferenceRunner.__new__(InferenceRunner)
    runner.inference_cfg = OmegaConf.create({'task': 'inverse_design'})
    feats = {'length_receptor': 3, 'length_all': 5, 'length_binder': 2,
             'trans_1': torch.randn(5, 3)}
    with patch('chordflow_inference_batch.inference_prepare', return_value=feats):
        runner.prepare_receptor('unused.pdb', hotspots=[1], precomputed_esm=np.ones((3, 2560)))
        embedding = runner.receptor_cache['esm_embedding']
        assert embedding.shape == (5, 2560)
        np.testing.assert_equal(embedding[:3], 1)
        np.testing.assert_equal(embedding[3:], 0)
        with pytest.raises(ValueError, match='Expected finite receptor ESM'):
            runner.prepare_receptor('unused.pdb', hotspots=[1], precomputed_esm=np.ones((2, 2560)))


def test_missing_pdb_fails_before_loading_model(tmp_path):
    cfg = OmegaConf.create({'pdb_path': str(tmp_path / 'absent.pdb'),
                            'inference': {'num_gpus': 1, 'seed': 42}})
    with patch('chordflow_inference_batch.InferenceRunner') as runner:
        with pytest.raises(FileNotFoundError, match='No PDB files matched'):
            main_loop.__wrapped__(cfg)
        runner.assert_not_called()
