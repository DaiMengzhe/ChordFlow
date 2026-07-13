# Training manifests

Local dataset CSV files are intentionally excluded from Git because their paths are machine-specific.

A training manifest must contain:

```text
combined_path,embedding_path,seq_len
```

Hotspots are derived from receptor--binder geometry while loading each complex.
No DSSP secondary-structure report or surface file is required. Legacy
`ss_path` and `surface_path` columns are accepted but ignored.

Pass the manifest explicitly when training:

```bash
python chordflow_train.py dataset.csv_path=/path/to/dataset.csv
```
