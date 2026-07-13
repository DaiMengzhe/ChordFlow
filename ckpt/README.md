# Model checkpoints

Checkpoint files are intentionally excluded from regular Git because they are larger than GitHub's normal file limit.

The weights-only checkpoints are:

```text
ckpt/ChordFlow.ckpt
ckpt/InduceFlow.ckpt
```

They contain the EMA model state dict only. Optimizer state, callbacks, training progress, hyperparameters, and duplicate non-EMA weights have been removed.

Store published weights in GitHub Releases, Git LFS, Hugging Face, Zenodo, or another artifact service and document the download URL in the root README.

Release page: https://github.com/DaiMengzhe/ChordFlow/releases/tag/v1.0.0
