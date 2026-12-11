# Inference weights

The [v2.0.0 release](https://github.com/DaiMengzhe/ChordFlow/releases/tag/v2.0.0) contains five SafeTensors files. From the repository root, run `python scripts/download_weights.py` to install the full set or `python scripts/download_weights.py --weights monomer monomer_ipa monomer_mlp` for the three single-chain models.

| Preset | File | Parameters | Source |
| --- | --- | ---: | --- |
| `binder` | `ChordFlow.safetensors` | 36,075,037 | ChordFlow |
| `peptide` | `ChordFlow-PEP.safetensors` | 36,075,037 | Peptide-adapted ChordFlow, used by InduceFlow |
| `monomer` | `ChordFlow-Monomer.safetensors` | 25,267,157 | GE-IPA and GSD |
| `monomer_ipa` | `ChordFlow-Monomer-IPA.safetensors` | 24,598,805 | Standard IPA and GSD |
| `monomer_mlp` | `ChordFlow-Monomer-MLP.safetensors` | 22,454,661 | GE-IPA and MLP |

The installer checks [SHA-256 digests](weights.json) before replacing a file. Use `--source-dir /path/to/release/files` for local copies, `--output-dir /path/to/models` for a different destination and `--verify-only` to check installed files offline. Set `inference.weights_dir` to the installation directory for inference.

The [packaging script](../scripts/package_weights.py) records the source digests. The receptor models use the published v1.0.0 EMA tensors. The single-chain models use the training checkpoint's `state_dict`, following the supplied inference scripts. The bundle's `multiflow_full`, `multiflow_reverse` and `multiflow_ipa` directories map to `monomer`, `monomer_ipa` and `monomer_mlp`, respectively. The model definitions and tensor keys establish the assignment.

Export preserves tensor values and removes training metadata. The runtime accepts the current parameter names with strict matching. The older Lightning files cannot be passed to the inference entry point.
