# Training manifests

Local dataset CSV files are intentionally excluded from Git because their paths are machine-specific.

A training manifest must contain:

```text
combined_path,seq_len,ss_path,surface_path
```

Pass the manifest explicitly when training:

```bash
python chordflow_train.py dataset.csv_path=/path/to/dataset.csv
```
