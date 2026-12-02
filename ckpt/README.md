# Model checkpoints

Run `python scripts/download_weights.py` from the repository root to install the trained tensors with the current GSD parameter names:

- `ckpt/ChordFlow.ckpt`: binder and sequence design.
- `ckpt/InduceFlow.ckpt`: peptide-adapted ChordFlow-PEP used by InduceFlow.

The installer checks the published source hashes before writing new weight files. Existing source files can be supplied through `--source-dir`. The runtime loader uses strict parameter matching and does not remap old names.

The tensors have not been retrained for the corrected GE-IPA direction transform. Reevaluate design performance before using this implementation for scientific comparisons. Checkpoints are excluded from Git because each exceeds GitHub's ordinary file-size limit.
