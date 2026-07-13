# ChordFlow

ChordFlow is a research codebase for protein binder design and sequence recovery. It combines a flow-matching structure/sequence model with ESM-2 receptor embeddings and PyTorch Lightning.

The repository currently supports:

- binder design from a target PDB;
- inverse design of chain B in an existing A/B complex;
- batch inference over multiple PDB files;
- model training from a prepared CSV manifest;
- an optional ChordFlow–Boltz closed-loop workflow through `induceflow.py`.

This is research software rather than a packaged Python library. Run the entry-point scripts from the repository root.

## Architecture

![ChordFlow architecture](docs/images/architecture.png)

## Repository layout

```text
ChordFlow/
├── chordflow_inference.py        # Repeated sampling for one PDB
├── chordflow_inference_batch.py  # Batch binder/inverse design
├── chordflow_train.py            # Training entry point
├── induceflow.py                 # Optional ChordFlow + Boltz loop
├── config/                       # Hydra configuration
├── data/                         # Dataset and structure feature code
├── docs/images/                  # Architecture and benchmark figures
├── model/                        # ChordFlow model and Lightning module
├── utils/                        # Tensor/geometry utilities
├── ckpt/                         # Local checkpoints (not tracked by Git)
└── database/                     # Local training manifests (not tracked by Git)
```

## Requirements

- Python 3.10 or newer
- PyTorch with a CUDA build suitable for your GPU
- PyTorch Geometric and `torch-scatter` matching that PyTorch/CUDA build
- enough GPU memory for ESM-2 `esm2_t36_3B_UR50D`

Create an environment and install PyTorch first using the command recommended by the official PyTorch installer. Install PyTorch Geometric using wheels compatible with that environment, then install the remaining dependencies:

```bash
conda create -n chordflow python=3.10
conda activate chordflow

# Install torch, torch-geometric, and torch-scatter for your CUDA version.
pip install -r requirements.txt
```

`pdbfixer` and `openmm` are also available from conda-forge if they are not available for your platform through pip.

Optional components:

- `boltz` for `induceflow.py`;
- `PeptideBuilder` for higher-quality target peptide initialization;
- PyMOL for the optional surface-generation helper in `data/binder_prepare.py`;
- ProteinMPNN, OpenFold, and micromamba for the disabled-by-default external training validation pipeline.

## Model checkpoint

The provided checkpoints contain only the EMA model weights; optimizer state, callbacks, training progress, hyperparameters, and duplicate non-EMA weights have been removed. Each compact checkpoint is about 138 MiB and still exceeds GitHub's normal 100 MB file limit.

Use these paths:

```text
ckpt/ChordFlow.ckpt    # regular binder and inverse-design inference
ckpt/InduceFlow.ckpt  # InduceFlow workflow
```

Download the weights from the GitHub Release:

- [ChordFlow.ckpt](https://github.com/DaiMengzhe/ChordFlow/releases/download/v1.0.0/ChordFlow.ckpt)
- [InduceFlow.ckpt](https://github.com/DaiMengzhe/ChordFlow/releases/download/v1.0.0/InduceFlow.ckpt)

Alternatively, override the path on the command line:

```bash
python chordflow_inference_batch.py \
  inference.ckpt_path=/absolute/path/to/chordflow.ckpt \
  pdb_path=/path/to/input.pdb
```

Legacy Lightning checkpoints can be converted with `scripts/slim_checkpoint.py`.

## Input conventions

Most workflows assume:

- chain A is the fixed target/receptor;
- chain B is the binder/design chain.

`binder_design` accepts a target PDB and generates chain B. `inverse_design` expects an A/B complex and redesigns chain B.

Hydra overrides use `key=value` syntax. Quote list values and glob patterns in the shell.

## Batch inference

Batch inference is the recommended entry point.

### Binder design

```bash
python chordflow_inference_batch.py \
  task=binder_design \
  "pdb_path=data/targets/*.pdb" \
  save_dir=outputs/binder_design \
  binder_len=120 \
  "hotspots=[20,55,91]" \
  inference.num_designs=8
```

If `hotspots=null`, the script selects a receptor residue automatically.

### Inverse design

```bash
python chordflow_inference_batch.py \
  task=inverse_design \
  "pdb_path=data/complexes/*.pdb" \
  save_dir=outputs/inverse_design \
  inference.num_designs=24
```

Recovered sequences are written as FASTA files, with a combined `all_designed_results.json` summary.

## Single-PDB repeated sampling

`chordflow_inference.py` loads one input and performs 100 generation rounds:

```bash
python chordflow_inference.py \
  task=binder_design \
  pdb_path=data/target.pdb \
  save_dir=outputs/single_target \
  binder_len=120 \
  inference.num_designs=8
```

Use the batch script for routine jobs when you want clearer per-input output handling.

## InduceFlow

`induceflow.py` builds a target peptide, generates initial binders with ChordFlow, recovers binder sequences, evaluates them with Boltz, and iterates over the best candidates.

```bash
python induceflow.py \
  target.sequence=ACDEFGHIKLMNPQRSTVWY \
  target.ss_tendency=HHHHHHHHHHHHHHHHHHHH \
  paths.output_dir=outputs/induceflow_demo \
  generation.initial_samples=4 \
  generation.max_initial_candidates=4 \
  generation.seqs_per_cycle=16 \
  generation.max_cycles=5
```

The `boltz` executable must be available in `PATH`, or configured through `tools.boltz_exec`.

## Binder success rate and diversity

### Binder success rate

Success rates for ChordFlow and RFdiffusion3 variants across the listed target proteins.

![Binder success rate](docs/images/binder-success-rate.png)

### Binder diversity

Number of passing structural clusters out of 400 designs for each target protein.

![Binder diversity](docs/images/binder-diversity.png)

## Training

The repository does not include the private training features referenced by the local manifest. Supply your own CSV:

```bash
python chordflow_train.py \
  dataset.csv_path=/path/to/dataset.csv \
  Training.num_devices=1 \
  Training.trainer.max_epochs=100
```

Required manifest columns:

```text
combined_path,seq_len,ss_path,surface_path
```

The referenced feature, secondary-structure, and surface files must exist on the machine running training.

External ProteinMPNN/OpenFold validation is disabled by default. To use it, configure `PROTEINMPNN_DIR`, `MICROMAMBA_EXE`, `OPENFOLD3_EXE`, and the expected environments, then set:

```bash
Training.external_validation.enabled=true
```

## Generated files

The following are intentionally ignored by Git:

- model checkpoints and tensor caches;
- local dataset manifests;
- Hydra, Lightning, and Weights & Biases logs;
- inference outputs and trajectories;
- Python/editor caches and local environments.

## Validation

Run the lightweight repository checks with:

```bash
python -m compileall -q .
python scripts/check_local_imports.py
```

Full inference and training validation require the GPU environment, checkpoint, and input data described above.

## License and citation

No license or citation metadata is included yet. Add the intended license and paper/preprint citation before announcing a public release.
