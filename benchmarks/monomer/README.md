# Monomer evaluation

Run `python scripts/monomer_metrics.py` from the repository root to regenerate [summary.json](summary.json). The script uses the Python standard library. All three tables contain numerical measurements from saved runs. They can be checked without downloading the models or rerunning ProteinMPNN and ESMFold.

## Five-length comparison

[benchmark.csv](benchmark.csv) contains 3,000 backbones from the Figure 1d–e source data, with eight refolding scRMSDs in ångströms per backbone. For each method and length, the denominator is 100 backbones. The score for each backbone is the minimum of its eight scRMSDs. A score strictly below 2 Å counts as a success. The final column gives the median of those minima at length 500.

| Method | 100 | 200 | 300 | 400 | 500 | Overall | Median at 500 (Å) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ChordFlow | 100 | 100 | 100 | 100 | 99 | 499/500 | 0.697 |
| MultiFlow | 99 | 99 | 100 | 97 | 78 | 473/500 | 1.097 |
| FrameFlow | 93 | 85 | 75 | 60 | 48 | 361/500 | 2.152 |
| RFdiffusion | 98 | 92 | 75 | 60 | 36 | 361/500 | 5.177 |
| FoldFlow | 99 | 94 | 85 | 55 | 33 | 366/500 | 3.887 |
| Chroma | 76 | 73 | 41 | 34 | 26 | 250/500 | 6.044 |

The source table comes from the manuscript figure archive. The three single-chain checkpoints were supplied with the separate four-length runs below. The available records do not establish which checkpoint produced the five-length results.

## Component substitutions

[ablations.csv](ablations.csv) covers 100 backbones at each of 70, 100, 200 and 300 residues per model. The eight `scrmsd_*` columns come from each backbone's `pmpnn_results.csv`. The separate `codesign_scrmsd` column measures the sequence sampled with that backbone. These two evaluations answer different questions.

| Preset | Attention | Sequence head | Best of eight ProteinMPNN sequences | Jointly sampled sequence |
| --- | --- | --- | ---: | ---: |
| `monomer` | GE-IPA | GSD | 398/400 (99.50%) | 385/400 (96.25%) |
| `monomer_ipa` | IPA | GSD | 392/400 (98.00%) | 357/400 (89.25%) |
| `monomer_mlp` | GE-IPA | MLP | 399/400 (99.75%) | 382/400 (95.50%) |

The manuscript describes a best-of-eight criterion for the ablation. Its percentages are closer to those in the archived direct co-design summaries. The standard IPA summary omits 11 length-300 samples present in the per-sample files. The archived Foldseek assignments cover only the successful co-designs in those summaries. No clustering was repeated for the best-of-eight sets.

| Preset | Manuscript designability | Saved direct co-design summary | Archived clusters |
| --- | ---: | ---: | ---: |
| `monomer` | 96.3% | 385/400 (96.25%) | 167 |
| `monomer_ipa` | 89.7% | 349/389 (89.72%) | 131 |
| `monomer_mlp` | 95.6% | 382/400 (95.50%) | 123 |

## Fixed-backbone sequence design

[inverse_folding.csv](inverse_folding.csv) contains the same 449 single-chain targets for each model, spanning 51–398 residues. Native recovery is the fraction of matching residues on each backbone. We average these fractions with equal weight per backbone. Refolding success uses scRMSD < 2 Å. Recovery and mean scRMSD include unsuccessful designs.

| Preset | Mean recovery | Mean scRMSD (Å) | Success |
| --- | ---: | ---: | ---: |
| `monomer` | 45.01% | 1.759 | 370/449 (82.41%) |
| `monomer_ipa` | 43.65% | 1.817 | 366/449 (81.51%) |
| `monomer_mlp` | 39.71% | 2.277 | 335/449 (74.61%) |

The table above uses the individual `sc_results.csv` records. The `summary_*` columns preserve the corresponding values in `all_top_samples.csv`, with blanks for absent entries. In both ablation files, `in_summary` identifies rows present in this archived aggregate.

| Preset | Archived recovery | Archived scRMSD (Å) | Archived success | Manuscript recovery / scRMSD / success |
| --- | ---: | ---: | ---: | --- |
| `monomer` | 45.04% | 1.761 | 368/446 (82.51%) | 45.0% / 1.76 Å / 82.5% |
| `monomer_ipa` | 43.65% | 1.817 | 366/449 (81.51%) | 43.6% / 1.82 Å / 81.5% |
| `monomer_mlp` | 39.68% | 2.242 | 330/443 (74.49%) | 39.7% / 2.27 Å / 74.6% |

For the MLP run, 421 of the 443 overlapping scRMSDs differ by more than numerical precision. The available files do not explain why. The script keeps the two sources separate and counts discrepancies at an absolute tolerance of 10⁻⁸ Å and relative tolerance of 10⁻⁹.

## Provenance

The main comparison retains the eight scRMSDs for each method, length and backbone identifier from the figure archive's `monomer_sequence_evaluations.csv`. The ablation and inverse-folding records come from the supplied monomer archive, SHA-256 `629d7edc654ed0231ee6af323c695ce183939d75956b852a68d02358aadaf18c`. Model labels follow the actual attention and sequence modules in each checkpoint. The tables omit machine-specific paths, training state and raw sequences.
