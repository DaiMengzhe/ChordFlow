# Computational checks

We tested the five inference files on 11 December 2026 using macOS arm64, Python 3.12.14, PyTorch 2.15.0, SafeTensors 0.8.0 and PyTorch Geometric 2.8.1 on CPU. See the [environment](validation/environment-macos-cpu.txt) and [file digests](validation/checkpoints.json).

## Checkpoint and CLI tests

All five source checksums matched. Each exported tensor had the same dtype and value as its source. Each file loaded with strict parameter matching and contained only model tensors. The original monomer training configurations and optimizer state are excluded. We also tested a Hydra multirun that switched between the three single-chain models and wrote separate output directories.

| Model | Generation | Fixed-backbone sequence design |
| --- | --- | --- |
| ChordFlow-Monomer | 70 residues, 500 steps | 100 residues, 100 steps |
| ChordFlow-Monomer-IPA | 70 residues, 100 steps | 100 residues, 100 steps |
| ChordFlow-Monomer-MLP | 70 residues, 100 steps | 100 residues, 500 steps |
| ChordFlow | 9 + 70 residues, 100 steps | 70 binder residues, 100 steps |
| ChordFlow-PEP | 9 + 70 residues, 100 steps | 70 binder residues, 100 steps |

These [ten CLI checks](validation/cli_outputs.json) used seed 42 and one design each. The single-chain inverse input was the 100-residue 7Y54 backbone in the supplied evaluation archive. We parsed the output structures, checked chain lengths and verified that all sequences used only the 20 natural amino-acid symbols. A separate test checked exact preservation of input translations and rotations in inverse mode. The receptor tests used zero ESM features and disabled structure repair.

The [training and sampling checks](validation/report.json) used synthetic 16-residue examples for each receptor model. All 1,359 computed gradient tensors were finite in each run. The [first-block equivariance checks](validation/equivariance.json) covered all four GE-IPA checkpoints, with a maximum relative L2 error below 0.000001 across five trials per file. The standard IPA ablation has no learned GE-IPA direction term.

## Repeating the checks

```bash
python -m pytest -q
python -m compileall -q model data utils scripts tests
python scripts/check_local_imports.py
python scripts/download_weights.py
python scripts/validate_weights.py
python scripts/smoke_model.py --checkpoints ckpt/ChordFlow.safetensors ckpt/ChordFlow-PEP.safetensors
python scripts/monomer_metrics.py
```

The regression suite passed 31 tests. These include preset selection, input validation, tensor-only export, strict metric thresholds, benchmark denominators, GSD masking, geometry, and InduceFlow scoring.

## Scope

The [benchmark analysis](../benchmarks/monomer/README.md) aggregates saved measurements. No sequences were refolded and no Foldseek clusters were recomputed for that analysis. The current GE-IPA implementation rotates learned directions with `Rv`, which differs from the original training code. The historical performance estimates therefore require a new benchmark before they can be attributed to this release.

Full training, CUDA execution, ESM-2 embedding generation, structure repair, Boltz-2 prediction and a complete InduceFlow trajectory were outside these checks.
