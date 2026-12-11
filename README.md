# ChordFlow

ChordFlow jointly samples protein backbones and amino-acid sequences. It can generate a monomer from its length, design a binder for a fixed receptor, or redesign a sequence on a fixed backbone.

![ChordFlow architecture and benchmarks](docs/images/chordflow-manuscript.png)

## Installation

```bash
conda env create -f environment.yml
conda activate chordflow
python scripts/download_weights.py
```

To download a single model, add `--weights monomer` or another preset from the table.

## Models

| `weights` | Model | Attention | Sequence decoder |
| --- | --- | --- | --- |
| `monomer` | ChordFlow-Monomer | GE-IPA | GSD |
| `monomer_ipa` | Attention ablation | IPA | GSD |
| `monomer_mlp` | Decoder ablation | GE-IPA | MLP |
| `binder` | ChordFlow | GE-IPA | GSD |
| `peptide` | ChordFlow-PEP | GE-IPA | GSD |

GE-IPA is geometry-enhanced invariant point attention. GSD is the geometry-conditioned sequence decoder.

## Inference

```bash
# Generate a 100-residue monomer
python chordflow_inference.py weights=monomer monomer_len=100

# Design a binder for the receptor in chain A
python chordflow_inference.py weights=binder pdb_path=target.pdb binder_len=100

# Sample four sequences on a fixed backbone
python chordflow_inference.py weights=monomer task=inverse_design \
  pdb_path=monomer.pdb inference.num_designs=4
```

For a peptide target, use `weights=peptide`. With either receptor model, `task=inverse_design` keeps chain A fixed and redesigns chain B. Results go to `outputs/inference/<weights>/`.

To compare the three monomer models in one run, use Hydra multirun.

```bash
python chordflow_inference.py -m weights=monomer,monomer_ipa,monomer_mlp \
  monomer_len=100 inference.seed=42
```

## InduceFlow

InduceFlow alternates binder sequence design with ChordFlow-PEP and complex prediction with Boltz-2.

```bash
python -m pip install boltz PeptideBuilder
python induceflow.py --config-name induceflow_cmyc
```

![InduceFlow workflow and predicted complexes](docs/images/induceflow-manuscript.jpeg)

[Model weights](ckpt/README.md) · [Methods and usage](docs/methods.md) · [Monomer benchmarks](benchmarks/monomer/README.md) · [Validation](docs/validation.md)
