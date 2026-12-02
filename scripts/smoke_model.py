"""Exercise current GSD weights with synthetic inputs; this is not a design benchmark."""
import argparse
import hashlib
import json
import platform
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from data.atom2pdb import atom37_to_pdb
from model.chordflow_module import ChordFlowModule


def fixture(length=16, receptor=5):
    trans = torch.randn(1, length, 3) * 4
    trans[0, :receptor, 0] = torch.arange(receptor) * 3.8
    fixed = torch.ones(1, length)
    fixed[:, :receptor] = 0
    return dict(
        trans_1=trans,
        rotmats_1=torch.eye(3).view(1, 1, 3, 3).repeat(1, length, 1, 1),
        aatypes_1=torch.randint(0, 20, (1, length)),
        fixed_mask=fixed, res_mask=torch.ones(1, length),
        residue_idx=torch.arange(length)[None] + fixed.long() * 200,
        chain_idx=fixed.long(), esm2_embedding=torch.zeros(1, length, 2560),
        hotspots=torch.tensor([[0, 0, 1, 0, 0] + [0] * (length - receptor)]),
    )


def run(checkpoint, output, timesteps):
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    with initialize_config_dir(version_base=None, config_dir=str(Path(__file__).resolve().parents[1] / 'config')):
        cfg = compose(config_name='inference', overrides=['inference.use_gpu=false', 'inference.seed=42'])
    module = ChordFlowModule.load_weights_from_checkpoint(checkpoint, cfg).cpu()
    module.flowmatcher.set_device(torch.device('cpu'))
    batch = fixture()
    noisy = module.flowmatcher.sample_batch(batch)
    module.train()
    loss_values = module.model_step(noisy)
    loss = loss_values['train_loss'].mean()
    if not torch.isfinite(loss):
        raise AssertionError('Non-finite training loss')
    loss.backward()
    gradients = [p.grad for p in module.parameters() if p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all() for g in gradients):
        raise AssertionError('Non-finite or absent gradients')
    module.zero_grad(set_to_none=True)
    module.eval()
    # Verify the complete network, including frame updates and GSD.
    with torch.no_grad():
        original = module.chord_flow(noisy)
        rotation, _ = torch.linalg.qr(torch.randn(3, 3))
        rotation[:, -1] *= torch.linalg.det(rotation)
        shift = torch.tensor([4., -7., 2.])
        moved = dict(noisy)
        moved['rotmats_t'] = rotation @ noisy['rotmats_t']
        for key in ['trans_t', 'trans_sc']:
            moved[key] = noisy[key] @ rotation.T + shift
        transformed = module.chord_flow(moved)
        expected = {
            'pred_trans': original['pred_trans'] @ rotation.T + shift,
            'pred_rotmats': rotation @ original['pred_rotmats'],
            'pred_logits': original['pred_logits'],
        }
        equivariance = {}
        for key, reference in expected.items():
            difference = transformed[key] - reference
            relative = float(difference.norm() / reference.norm().clamp_min(1e-12))
            if relative > 1e-5:
                raise AssertionError(f'Full-model equivariance failed for {key}: {relative}')
            equivariance[key] = {'relative_l2_error': relative,
                                  'max_absolute_error': float(difference.abs().max())}
    records = {}
    for task in ['binder_design', 'inverse_design']:
        with torch.no_grad():
            result = module.flowmatcher.inference_sample(
                receptor_len=5, model=module.chord_flow,
                fixed_mask=batch['fixed_mask'], num_timesteps=timesteps,
                trans_1=batch['trans_1'], rotmats_1=batch['rotmats_1'],
                aatypes_1=batch['aatypes_1'], residue_idx=batch['residue_idx'],
                chain_idx=batch['chain_idx'], esm_embedding=batch['esm2_embedding'],
                hotspots=batch['hotspots'], binder_design=task == 'binder_design',
                inverse_design=task == 'inverse_design', separate_t=True,
            )
        atoms, seq = result[0][-1].cpu(), result[2][-1].cpu()
        assert atoms.shape == (1, 16, 37, 3) and torch.isfinite(atoms).all()
        assert seq.shape == (1, 16) and ((seq >= 0) & (seq < 20)).all()
        torch.testing.assert_close(seq[:, :5], batch['aatypes_1'][:, :5])
        if task == 'inverse_design':
            # The sampler recentres the entire complex before prediction.
            torch.testing.assert_close(
                atoms[0, :, 1] - atoms[0, :1, 1],
                batch['trans_1'][0] - batch['trans_1'][0, :1], atol=1e-4, rtol=1e-4)
        path = output / f'{checkpoint.stem}_{task}.pdb'
        atom37_to_pdb(str(path), atoms[0].numpy(), aatype=seq[0].numpy(),
                      chain_index=batch['chain_idx'][0].numpy(), overwrite=True)
        records[task] = {'atoms_shape': list(atoms.shape), 'sequence_tokens': seq[0].tolist(), 'pdb': str(path)}
    return dict(checkpoint=checkpoint.name, sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                parameter_count=sum(p.numel() for p in module.parameters()), strict_load=True,
                training_loss=float(loss.detach()), gradient_tensors=len(gradients),
                finite_gradients=True, full_model_equivariance=equivariance, sampling=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('outputs/smoke'))
    parser.add_argument('--timesteps', type=int, default=3)
    args = parser.parse_args()
    if args.timesteps < 2:
        parser.error('--timesteps must be at least 2')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    report = dict(python=platform.python_version(), torch=torch.__version__, platform=platform.platform(),
                  device='cpu', synthetic_inputs=True, esm='zero test features; ESM-2 not run',
                  timesteps=args.timesteps, results=[])
    for checkpoint in args.checkpoints:
        print(f'Testing {checkpoint.name}', flush=True)
        report['results'].append(run(checkpoint, args.output, args.timesteps))
        print(f'Passed {checkpoint.name}', flush=True)
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
