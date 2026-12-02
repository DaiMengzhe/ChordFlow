# ChordFlow

ChordFlow jointly generates protein backbones and amino-acid sequences by flow matching. The backbone is represented as residue-level rigid frames; the sequence evolves from masked tokens to amino-acid identities. This repository contains the model, training code, receptor-conditioned binder design, structure-conditioned sequence design, and the InduceFlow workflow for peptide targets.

The computational methods and figures follow *MYC-MAIN DOCUMENT-1201-YSY*. The manuscript also reports unconditional monomer generation. The entry points distributed here cover binder and sequence design; the monomer benchmark model and evaluation pipeline are not included.

## Model

Eight refinement blocks update the backbone using geometry-enhanced invariant point attention (**GE-IPA**), Transformer layers, and local frame updates. A **geometry-conditioned sequence decoder (GSD)** predicts amino-acid identities from the shared residue features and the updated backbone.

GSD builds a graph with up to 30 nearest Cα entries per residue, including the residue itself. Its edges encode 25 ordered distances between N, Cα, C, O and virtual Cβ atoms, relative sequence positions, and receptor–binder boundaries. Ten graph-processing layers update these representations before sequence prediction. The output vocabulary contains 20 amino acids and a mask token; the mask token is excluded from the final sequence.

![ChordFlow architecture and computational benchmarks from manuscript Figure 1](docs/images/chordflow-manuscript.png)

Figure 1 shows the architecture, design tasks, component ablations, monomer benchmarks, and binder screening results. These are manuscript results, not results produced by the installation checks below. The monomer benchmark and component ablations use different evaluation sets. Binder co-design evaluates one sequence per backbone; the redesign conditions evaluate four. See the [figure provenance](docs/figure-provenance.md) for the source files.

The decoder is implemented in [`model/gsd.py`](model/gsd.py), with graph layers in [`model/gsd_graph.py`](model/gsd_graph.py). The decoder is registered as `ChordFlowModel.gsd`. GE-IPA rotates local directions into the global frame using `Rv`.

## Installation

Run commands from the repository root. The existing CUDA environment uses Python 3.10, PyTorch 2.0.1, and CUDA 11.7:

```bash
conda env create -f environment.yml
conda activate chordflow
```

For an existing environment, install PyTorch for your hardware, then install the remaining packages:

```bash
python -m pip install -r requirements.txt
```

Graph reductions use PyTorch Geometric's scatter interface; a separate `torch-scatter` build is optional. OpenMM and PDBFixer can be installed through conda-forge. They are used by optional structure-repair utilities. Boltz-2 is required for InduceFlow, and PeptideBuilder is used for peptide initialization:

```bash
python -m pip install boltz PeptideBuilder
```

ESM-2 `esm2_t36_3B_UR50D` supplies receptor embeddings. Its weights are downloaded on first use unless an embedding is supplied with `esm_path`. A CUDA GPU is recommended for production inference. Set `inference.use_gpu=false` for CPU execution; this does not reduce the memory required by ESM-2.

## Weights

Install the trained tensors in the current GSD format:

```bash
python scripts/download_weights.py
```

This downloads the two [v1.0.0 source checkpoints](https://github.com/DaiMengzhe/ChordFlow/releases/tag/v1.0.0), verifies their SHA-256 checksums, and writes `ckpt/ChordFlow.ckpt` and `ckpt/InduceFlow.ckpt` with the current `gsd` parameter names. The model loader accepts these names strictly; the original release files cannot be loaded directly.

For source checkpoints already on disk:

```bash
python scripts/download_weights.py --source-dir /path/to/source/checkpoints
```

`ChordFlow.ckpt` is used for binder co-design and sequence design. `InduceFlow.ckpt` contains the peptide-adapted model called ChordFlow-PEP in the manuscript. Each file is about 138 MiB and contains inference weights, not optimizer state. The installation changes parameter names only; it does not retrain the model. The corrected GE-IPA computation changes model behavior, so its design performance still requires evaluation.

Set `inference.ckpt_path` to use a different installed checkpoint location, or `tools.ckpt_path` for InduceFlow.

## Binder design

Provide a PDB with the receptor in chain A. ChordFlow keeps the receptor fixed and generates chain B:

```bash
python chordflow_inference_batch.py \
  task=binder_design \
  pdb_path=data/target.pdb \
  save_dir=outputs/binder_design \
  binder_len=100 \
  inference.num_designs=8 \
  inference.seed=42
```

Hotspots use one-based positions in the receptor sequence. Add `"hotspots=[20,55,91]"` to specify a site. If omitted, the code samples an exposed receptor residue from its geometry. A surface mesh is not required.

Use a quoted glob such as `"pdb_path=data/targets/*.pdb"` to process several targets. The batch entry point is preferred for routine sampling. `chordflow_inference.py` is the older entry point and performs 100 sampling rounds.

## Structure-conditioned sequence design

Provide an A/B complex. This mode retains the supplied backbone and receptor sequence while sampling binder sequences:

```bash
python chordflow_inference_batch.py \
  task=inverse_design \
  pdb_path=data/complex.pdb \
  save_dir=outputs/sequence_design \
  inference.num_designs=4 \
  inference.seed=42
```

Sequences are written as FASTA files and collected in `all_designed_results.json`. Receptor hotspots are inferred from the A–B interface unless supplied explicitly.

## InduceFlow

InduceFlow alternates fixed-backbone binder sequence design with Boltz-2 complex prediction. The target sequence stays fixed. Boltz-2 can change both peptide and binder conformations, and the selected complex becomes the template for the next round.

The c-Myc preset uses the manuscript's nine-residue target `SVRVLRQIS`, binder lengths of 70–125 residues, 16 sequences per cycle, and at most five cycles:

```bash
python induceflow.py --config-name induceflow_cmyc \
  paths.output_dir=outputs/cmyc \
  generation.initial_samples=4 \
  generation.max_initial_candidates=4 \
  generation.seed=42
```

Candidates are ranked by `0.8 × ipTM + 0.2 × pTM`. The preset stops when both pTM and ipTM exceed 0.80; target-peptide pLDDT is recorded separately. A score decrease within `optimization.rollback_tolerance` can be explored; larger decreases return to the best structure encountered. The tolerance remains configurable because this numerical setting is not specified in the supplied main manuscript. The example uses four initial candidates as a small run, not the manuscript's complete screening campaign.

The original `induceflow` configuration remains available for the earlier ipSAE-based search. Its defaults differ from the c-Myc preset. `InduceFlow.ckpt` remains the checkpoint filename for both configurations. Boltz inputs use empty MSAs and no templates.

![InduceFlow peptide-target workflow and computational predictions from manuscript Figure 2](docs/images/induceflow-manuscript.jpeg)

Figure 2 includes epitope selection, the proposed binding mechanism, iterative design, and predicted complexes. The starting-sequence text in panel C is illustrative; the c-Myc preset uses `SVRVLRQIS` from the manuscript methods. These predictions do not establish experimental binding activity.

## Training

Prepare a CSV manifest with these columns:

```text
combined_path,embedding_path,seq_len
```

`combined_path` points to a prepared feature pickle, and `embedding_path` to the corresponding receptor ESM embedding. Hotspots are derived from receptor–binder Cα distances. The training data and the complete benchmark evaluation records are not distributed here.

```bash
python chordflow_train.py \
  dataset.csv_path=/path/to/dataset.csv \
  Training.num_devices=1 \
  Training.trainer.max_epochs=100
```

The active objective combines translation, rotation-vector, and amino-acid losses. Configuration fields for auxiliary backbone and pair losses are retained from development, but those terms are not active in the current training step. External ProteinMPNN/OpenFold validation is disabled by default; configure its tools before setting `Training.external_validation.enabled=true`.

## Checks

```bash
python -m pytest -q
python scripts/check_local_imports.py
python scripts/smoke_model.py --checkpoints ckpt/ChordFlow.ckpt ckpt/InduceFlow.ckpt
```

The smoke test loads the released weights strictly, runs the full ChordFlow network, evaluates a training loss and gradients, and samples backbone coordinates and sequences. Its small synthetic inputs, including zero ESM features, test execution and tensor consistency. They are not a substitute for a real target run or a benchmark. See [validation results](docs/validation.md) for the environment, measured results, and remaining checks.

GE-IPA uses the corrected direction rotation throughout. Both the attention block and the complete network pass the tested rigid-transformation checks. The manuscript benchmarks predate this correction and have not been rerun. See the [validation report](docs/validation.md) for numerical errors and test scope.

## Source map

| Path | Purpose |
| --- | --- |
| `model/chordflow_model.py` | Backbone refinement and GSD integration |
| `model/geometry_enhanced_ipa.py` | GE-IPA |
| `model/gsd.py`, `model/gsd_graph.py` | Geometry-conditioned sequence decoding |
| `data/flow_matcher.py` | Continuous and categorical flow sampling |
| `chordflow_inference_batch.py` | Binder and sequence-design entry point |
| `induceflow.py` | Peptide design, prediction, and selection loop |
| `config/induceflow_cmyc.yaml` | c-Myc computational preset |

Publication details and a repository license have not yet been supplied. This README does not assign either.
