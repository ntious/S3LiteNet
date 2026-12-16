# Data

No dataset files are included in this repository. `s3litenet prepare` downloads each dataset from a public
Hugging Face mirror **at a pinned commit** (`configs/datasets.yaml`). That makes the raw bytes and every
downstream artefact reproducible. The original providers' terms of use apply. Please cite the original
dataset papers, listed below, when you use the data.

| Dataset | Original provider | Mirror used (pinned revision) | Files | Raw records |
|---|---|---|---|---|
| UNSW-NB15 | UNSW Canberra Cyber | `wwydmanski/UNSW-NB15` @ `961c58a` | official training + testing partitions | 257,673 |
| NSL-KDD | Canadian Institute for Cybersecurity, UNB | `Mireu-Lab/NSL-KDD` @ `e755a22` | KDDTrain+ / KDDTest+ | 185,559 |
| CIC-IDS2017 | Canadian Institute for Cybersecurity, UNB | `c01dsnap/CIC-IDS2017` @ `4e9edfa` | 8 MachineLearningCVE day files | 2,830,743 |
| TON_IoT (network) | UNSW Canberra Cyber | `codymlewis/TON_IoT_network` @ `b953d93` | `train_test_network.csv` | 211,043 |

The partitions supplied with each dataset are pooled and then re-split. This study uses its own
stratified 70/10/20 split, as described in the paper.

## Processing (paper Section 4.1)

`src/s3litenet/data.py` runs these steps in order. The cleaning steps use no fitted statistics. Every fitted
step uses the training partition only.

1. Normalise column names to lowercase with underscores. Name collisions get suffixes `__2`, `__3`, …
2. Make the label binary: 0 = benign/normal, 1 = attack/anomaly.
3. Dataset type fixes. NSL-KDD binary nominal fields are cast to integers.
4. Remove label-adjacent and identifier columns. The lists are explicit and are checked to exist.

   | Dataset | Removed columns |
   |---|---|
   | UNSW-NB15 | `attack_cat` |
   | CIC-IDS2017 | `destination_port` |
   | TON_IoT | `type`, `src_ip`, `src_port`, `dst_ip`, `dst_port` |
   | NSL-KDD | none |

5. Replace ±inf with missing. Convert object columns to numbers when more than 95% of a sample of non-missing values parse as numbers.
6. Drop columns that are at least 50% missing, then constant columns.
7. **Remove exact duplicate records** (all retained columns plus the label) before splitting. This stops
   identical records from appearing in both the training and test partitions.
8. Two stratified splits with `random_state=42` give 70% train, 10% validation and 20% test.
9. Fit on the training partition only, then apply to all three partitions:
   - numeric columns: median imputation, then min-max scaling;
   - categorical columns: mode imputation, then one-hot encoding with unknown categories ignored.
10. Fit a random forest on up to 60,000 training records (200 trees, depth 8, `random_state=42`). Rank
    features by mean |SHAP| (TreeExplainer) and keep the top 12. If SHAP fails, the run stops; there is no
    silent fallback.

Each `data/processed/<dataset>/manifest.json` records:
- row counts at every step and the removed columns;
- the selected features and their SHAP importances;
- the class counts of each split;
- SHA-256 hashes of the processed files;
- an overlap diagnostic: the share of test rows whose 12-feature vector also appears in the training split.

## Residual overlap after projection to 12 features

De-duplication works on full records. Two records that differ only in removed or unselected columns can
still share the same 12-feature vector. The final pipeline gives these shares of test rows with a vector
also seen in training:

| Dataset | Test rows with a feature vector seen in training |
|---|---|
| UNSW-NB15 | 5.1% |
| NSL-KDD | 24.1% |
| CIC-IDS2017 | 28.4% |
| TON_IoT | 88.9% |

For this reason, `results/tables/table_novel_test_subset.*` also reports every model on the test rows
whose feature vector does not occur in training.

## References for the original datasets

- N. Moustafa and J. Slay, "UNSW-NB15: a comprehensive data set for network intrusion detection systems," MilCIS, 2015.
- M. Tavallaee, E. Bagheri, W. Lu and A. A. Ghorbani, "A detailed analysis of the KDD CUP 99 data set," IEEE CISDA, 2009.
- I. Sharafaldin, A. H. Lashkari and A. A. Ghorbani, "Toward generating a new intrusion detection dataset and intrusion traffic characterization," ICISSP, 2018.
- N. Moustafa, "A new distributed architecture for evaluating AI-based security systems at the edge: Network TON_IoT datasets," Sustainable Cities and Society, 2021.
