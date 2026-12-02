# Computational validation

Validation date: 2 December 2026. This revision starts from GitHub commit `5e13749` on `DaiMengzhe/ChordFlow`. Tests ran on macOS arm64, Python 3.12.14, PyTorch 2.15.0 and PyTorch Geometric 2.8.1, using the CPU. Installed versions are recorded in [environment-macos-cpu.txt](validation/environment-macos-cpu.txt). The supplied CUDA environment was not exercised on this machine.

## Current implementation

The sequence decoder is registered as `gsd`. The old module files, class aliases, automatic checkpoint-key remapping and optional direction convention have been removed. GE-IPA always rotates local directions with `Rv`.

The two supplied checkpoints were installed with the new GSD parameter names. Each installation renamed 307 tensor keys and left every tensor value unchanged. The model loader uses strict key matching. The [checkpoint record](validation/checkpoints.json) lists source and installed-file hashes. These weights have not been retrained for the corrected geometry calculation.

## Results

| Check | Result |
| --- | --- |
| Regression suite | 18 tests passed |
| Python compilation and local imports | Passed |
| Weight installation with both published source files | Passed; source checksums verified and tensor values preserved |
| Strict loading of both installed checkpoints | Passed; 36,075,037 parameters each |
| Full-network training loss and backward pass | Finite loss and all 1,359 computed gradient tensors finite for each checkpoint |
| Full-network binder and inverse-design sampling | Passed for both checkpoints on a 16-residue synthetic input |
| Binder CLI with ChordFlow weights | Wrote a PDB with a 9-residue chain A and 70-residue chain B; 100 sampling steps |
| Binder CLI with InduceFlow weights | Wrote a PDB with a 9-residue chain A and 70-residue chain B; 100 sampling steps |
| Inverse-design CLI with ChordFlow weights | Wrote two 70-residue binder FASTA sequences; 100 sampling steps |

The full-network checks used the actual installed model weights, without relaxing strict loading or substituting a dummy model. The smoke-test training losses were 6.325333 for ChordFlow and 6.486121 for InduceFlow. These are execution checks on synthetic data, not estimates of design quality. The loss calculation and backward pass were exercised; a complete training job was not run.

The CLI target was a PeptideBuilder initialization of `SVRVLRQIS`. All CLI and network smoke tests used **zero-valued ESM features**. The CLI runs also set `flowmatcher.fix=false`, so they did not exercise PDBFixer side-chain repair. Generated structures and sequences are test artifacts, not candidate binders. Their chain lengths, sequence lengths and amino-acid alphabets were checked after writing.

Raw records are available in [the model smoke report](validation/report.json) and [CLI output checks](validation/cli_outputs.json).

## Rigid-transformation checks

The first GE-IPA block was checked on five fixed random inputs per checkpoint. The complete network was checked on one fixed synthetic input per checkpoint, including residue/pair embeddings, all eight backbone refinement blocks, frame updates and GSD. Inputs were rotated and translated together; predicted coordinates and rotations were compared with the corresponding transformed outputs, and sequence logits were compared directly. The relative L2 acceptance threshold was `1e-5`.

| Checkpoint | First GE-IPA block | Full-network translations | Full-network rotations | Full-network logits |
| --- | --- | --- | --- | --- |
| ChordFlow | 5.15478e-7 | 4.42197e-7 | 4.78769e-7 | 9.84161e-7 |
| InduceFlow | 4.92152e-7 | 5.51083e-7 | 1.80469e-6 | 7.51776e-7 |

All tested errors fall below the threshold. These numerical checks do not prove equivariance for every possible input or establish design performance. See [attention-block trials](validation/equivariance.json) and [full-network results](validation/report.json). The manuscript's historical benchmarks have not been rerun with this corrected implementation.

## Reproducing the checks

From the repository root, with dependencies installed:

```bash
python scripts/download_weights.py
python -m pytest -q
python -m compileall -q model data utils scripts tests
python scripts/check_local_imports.py
python scripts/smoke_model.py \
  --checkpoints ckpt/ChordFlow.ckpt ckpt/InduceFlow.ckpt
python scripts/check_equivariance.py \
  ckpt/ChordFlow.ckpt ckpt/InduceFlow.ckpt \
  --output outputs/equivariance.json
```

The installer was tested with local copies of both source files using `--source-dir`; its network download step was not exercised locally. The CPU regression job is configured in `.github/workflows/checks.yml`.

## Other execution fixes

The decoder scatters sparse graph outputs back to their original padded positions, and masked residues are excluded from valid nearest-neighbour links. PyTorch Geometric scatter operations remove the requirement for a separate compiled `torch-scatter` extension. Inverse design pads receptor ESM features over binder positions and checks feature shape and finite values. Inference respects CPU selection, separates batch outputs, and records generated PDBs in its summary. The missing training time/temperature settings are present.

The c-Myc preset uses the manuscript target, binder-length range, sequence budget and cycle limit. InduceFlow supports composite confidence ranking, validates finite scores, pairs prediction files by model, checks PAE alignment and explicitly requests a Boltz seed and full PAE output.

## Remaining validation

ESM-2 embedding generation, Boltz-2 prediction, a complete InduceFlow optimization trajectory, CUDA execution, side-chain repair, full training and manuscript benchmark reproduction have **not** been run here. The necessary environment, weights or datasets were not available in the tested setup. The supplied manuscript does not establish the exact historical checkpoint provenance or rollback tolerance; the c-Myc preset follows its stated settings and uses the configurable tolerance of 0.03. Passing these execution tests does not establish the manuscript's success rates, affinities or biological conclusions.
