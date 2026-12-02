"""Test GE-IPA under rigid transformations using the supplied checkpoint weights.

Synthetic random feature tensors are numerical unit-test inputs, not protein
design results. This test covers one attention block, not the full generator.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from omegaconf import OmegaConf
from data.common.rigid_utils import Rigid, Rotation
from model.geometry_enhanced_ipa import GeometryEnhancedInvariantPointAttention


def proper_rotations(shape):
    q, _ = torch.linalg.qr(torch.randn(*shape, 3, 3, dtype=torch.float32))
    q[..., :, -1] *= torch.linalg.det(q)[..., None]
    return q


def audit(checkpoint, trials=5):
    cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / 'config/chordflow.yaml')
    config = cfg.model.binder_design.ipa_cfg
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    state = state.get('ema_weights', state.get('state_dict', state))
    prefix = 'chord_flow.chordflow_model.docker.ipa_0.'
    weights = {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
    if not weights:
        raise ValueError('No first-block GE-IPA weights found')
    records = []
    model = GeometryEnhancedInvariantPointAttention(config).float().eval()
    model.load_state_dict(weights, strict=True)
    for seed in range(trials):
        torch.manual_seed(seed)
        s = torch.randn(1, 8, config.c_s, dtype=torch.float32)
        z = torch.randn(1, 8, 8, config.c_z, dtype=torch.float32)
        r = Rigid(Rotation(rot_mats=proper_rotations((1, 8))),
                  torch.randn(1, 8, 3, dtype=torch.float32))
        global_r = Rigid(Rotation(rot_mats=proper_rotations((1, 1))),
                         torch.randn(1, 1, 3, dtype=torch.float32))
        with torch.no_grad():
            y = model(s, z, r, torch.ones(1, 8))
            yt = model(s, z, global_r.compose(r), torch.ones(1, 8))
        error = float((y-yt).abs().max())
        records.append({'checkpoint': Path(checkpoint).name, 'block': 0,
                        'direction_transform': 'Rv', 'seed': seed,
                        'max_absolute_error': error,
                        'relative_l2_error': float((y-yt).norm()/y.norm().clamp_min(1e-12))})
        # Rigid stores rotations as float32. Use relative error to account
        # for the activation scale, while retaining absolute errors above.
        if records[-1]['relative_l2_error'] > 1e-5:
            raise AssertionError(f'Corrected block failed: {records[-1]}')
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    records = [r for ckpt in args.checkpoints for r in audit(ckpt)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2)+'\n')
    for name in dict.fromkeys(r['checkpoint'] for r in records):
        values = [r['relative_l2_error'] for r in records if r['checkpoint'] == name]
        print(name, 'maximum relative L2 error', max(values))
