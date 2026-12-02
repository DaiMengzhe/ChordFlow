import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from hydra import compose, initialize
from induceflow import InduceFlow, CandidateMetrics, build_induceflow_args


def flow():
    with initialize(version_base=None, config_path='../config'):
        cfg = compose(config_name='induceflow_cmyc')
    obj = InduceFlow.__new__(InduceFlow)
    obj.args = build_induceflow_args(cfg)
    return obj


def test_manuscript_preset_and_score():
    f = flow()
    assert f.args.target_seq == 'SVRVLRQIS'
    assert (f.args.binder_len_min, f.args.binder_len_max) == (70, 125)
    assert f.args.max_cycles == 5 and f.args.seqs_per_cycle == 16
    assert f._quality_score({'ptm': .75, 'iptm': .90}) == pytest.approx(.87)
    assert f._quality_gate_status({'ptm': .81, 'iptm': .81})[0]
    assert not f._quality_gate_status({'ptm': .80, 'iptm': .95})[0]
    assert not f._quality_gate_status({'ptm': float('nan'), 'iptm': .95})[0]
    with pytest.raises(ValueError):
        f._quality_score({'ptm': .9, 'iptm': float('nan')})


def test_pae_rejects_ambiguous_mapping():
    f = flow()
    for a in [np.zeros((4, 4)), np.zeros((3, 4)), np.full((3, 3), np.nan), np.full((3, 3), -1.)]:
        assert f._load_ipsae_pae(None, a, np.ones(3, dtype=bool), 3) is None
    a = np.arange(16).reshape(4, 4)
    mask = np.array([True, False, True, True])
    np.testing.assert_equal(f._load_ipsae_pae(None, a, mask, 3), a[np.ix_(mask, mask)])


def test_prediction_files_are_paired_by_model(tmp_path):
    f = flow()
    p = tmp_path / 'seq_000'
    p.mkdir()
    for n in [0, 1]:
        for name in [f'seq_000_model_{n}.pdb', f'confidence_seq_000_model_{n}.json', f'pae_seq_000_model_{n}.npz']:
            (p / name).touch()
    def parse(j, s, pae):
        assert j.stem.removeprefix('confidence_') == s.stem
        assert pae.stem.removeprefix('pae_') == s.stem
        return CandidateMetrics()
    with patch.object(f, 'parse_prediction_metrics', side_effect=parse):
        candidates = f.collect_boltz_candidates(tmp_path, ['AAA'], 'init_000', 0)
    assert len(candidates) == 2
    assert len({c.candidate_id for c in candidates}) == 2


def test_boltz_command_requests_pae_seed_and_preserves_quoting():
    f = flow()
    f.args.seed = '42'
    f.args.boltz_extra_args = '--cache "/tmp/cache path"'
    with patch.object(f, '_run_command') as run:
        f.run_boltz_predict(Path('in'), Path('out'))
    command = run.call_args.args[0]
    assert '--write_full_pae' in command
    assert command[command.index('--seed') + 1] == '42'
    assert '/tmp/cache path' in command
