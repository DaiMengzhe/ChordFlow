# Methods and usage

The [model presets](../ckpt/README.md) select a network and its sampling schedule. For generation and inverse folding, the full monomer uses 500 and 100 steps, the MLP variant uses 100 and 500, and the other models use 100 for both tasks. The step counts follow the saved run configurations. For a comparison at a common step count, set `flowmatcher.sampling.num_timesteps=100`. Use `inference.use_gpu=false` for CPU execution. The default preset is `binder`. See [checkpoint details](../ckpt/README.md) for filenames, parameter counts and offline installation.

## Single-chain generation

Generate one 100-residue backbone and its sequence without a receptor or ESM embedding.

```bash
python chordflow_inference.py weights=monomer monomer_len=100 inference.seed=42
```

The sampler starts from centered Gaussian coordinates, random rotations and masked residues. It updates translations by Euler integration, rotations along SO(3) geodesics and identities by progressive unmasking with stochastic remasking. Predicted coordinates and sequence logits from the previous evaluation provide self-conditioning.

To run all three single-chain models in sequence, use Hydra's multirun mode.

```bash
python chordflow_inference.py -m weights=monomer,monomer_ipa,monomer_mlp \
  monomer_len=100 inference.num_designs=1 inference.seed=42
```

Each preset writes to its own directory under `outputs/inference/`. A generated chain has a backbone PDB and a FASTA file. The run also writes `run_metadata.json` and `all_designed_results.json`. Use `save_dir` to keep separate runs of the same preset.

## Fixed-backbone sequence design

Add `task=inverse_design` to any preset. Single-chain models read one protein chain with N, Cα and C coordinates for every residue. The backbone stays fixed while all residue identities are sampled.

```bash
python chordflow_inference.py weights=monomer task=inverse_design \
  pdb_path=data/monomer.pdb save_dir=outputs/monomer_sequences \
  inference.num_designs=4 inference.seed=42
```

For a complex, use `weights=binder` or `weights=peptide` with a PDB containing receptor chain A and binder chain B. Both backbones and the chain A sequence stay fixed. The output FASTA files contain the new chain B sequences.

```bash
python chordflow_inference.py weights=binder task=inverse_design \
  pdb_path=data/complex.pdb save_dir=outputs/binder_sequences \
  inference.num_designs=4 inference.seed=42
```

## Receptor-conditioned design

Supply the receptor as chain A. ChordFlow generates chain B and restores the receptor after each step.

```bash
python chordflow_inference.py weights=binder pdb_path=data/target.pdb \
  binder_len=100 inference.num_designs=8 inference.seed=42
```

For a peptide target, switch to `weights=peptide`. Hotspots are one-based receptor sequence positions, for example `"hotspots=[20,55,91]"`. Without a list, the sampler chooses an exposed residue for co-design or infers the interface for sequence design. A quoted glob such as `"pdb_path=data/targets/*.pdb"` processes several inputs.

Both receptor presets use ESM-2 `esm2_t36_3B_UR50D`. Its weights download on first use. For a precomputed embedding, supply `esm_path` with one row per receptor residue and 2,560 features per row. Use a separate run for each distinct precomputed receptor embedding. Set `flowmatcher.fix=false` to skip structure repair.

## Architecture

Eight refinement blocks update residue frames and shared features. [Geometry-enhanced invariant point attention](../model/geometry_enhanced_ipa.py) (GE-IPA) adds a learned geometric bias to invariant point attention. The [geometry-conditioned sequence decoder](../model/gsd.py) (GSD) builds a graph of up to 30 nearest Cα entries per residue, including the residue itself. Edges encode 25 ordered atom-pair distances among N, Cα, C, O and virtual Cβ, relative sequence offsets and design boundaries.

The monomer models were trained separately on the MultiFlow monomer collection. Their checkpoints have four Transformer layers per refinement block and, where present, eight GSD layers. The receptor models have six Transformer layers per block and ten GSD layers. The ten-layer description in the manuscript applies to the receptor checkpoints. All models exclude the mask token from final sequences.

## InduceFlow

InduceFlow uses the peptide-adapted model, ChordFlow-PEP, to redesign binder sequences on a fixed complex. Boltz-2 predicts a new complex after each round, so both chains can change conformation between rounds. Install the additional tools with `python -m pip install boltz PeptideBuilder`.

```bash
python induceflow.py --config-name induceflow_cmyc \
  paths.output_dir=outputs/cmyc generation.initial_samples=4 \
  generation.max_initial_candidates=4 generation.seed=42
```

The c-Myc preset uses target `SVRVLRQIS`, binder lengths of 70–125 residues, 16 sequences per cycle and up to five cycles. It ranks predictions by `0.8 × ipTM + 0.2 × pTM` and stops when both scores exceed 0.80. The example uses four starting candidates. The rollback tolerance is configurable because the manuscript does not specify its numerical value.

The figures show the original computational results. [Figure provenance](figure-provenance.md) gives their source and scope.

## Training and validation

The training entry point expects a CSV with `combined_path`, `embedding_path` and `seq_len` columns for prepared complex features and receptor embeddings. The separate-time task probabilities are 0.8 for joint recovery, 0.1 for inverse folding and 0.1 for forward folding. The optimizer is AdamW with an initial learning rate of 0.0001. Training refreshes a single tensor-only file. This export cannot resume optimizer state. The original training collections are not included.

```bash
python chordflow_train.py dataset.csv_path=/path/to/dataset.csv Training.num_devices=1
python -m pytest -q
python scripts/check_local_imports.py
python scripts/validate_weights.py
```

The [validation report](validation.md) covers strict loading, sampling and numerical checks. This implementation rotates local directions with `Rv` in GE-IPA. The released tensors have not been retrained for that correction. The [historical benchmarks](../benchmarks/monomer/README.md) come from archived measurements.
