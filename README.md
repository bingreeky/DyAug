# DyAug

## Setup

```sh
python -m pip install -r requirements.txt
```

Datasets download to `data/original/`. Checkpoints are saved in `weights/`.

## Results

Mean test ROC-AUC and AP (%) across seeds 43–47. Each run uses the checkpoint with the highest validation ROC-AUC.

| Dataset | DySAT AUC | DySAT AP | GCN+GRU AUC | GCN+GRU AP |
|:--------|----------:|---------:|------------:|-----------:|
| COLLAB | 97.38 | 97.58 | 97.35 | 97.56 |
| Yelp | 86.36 | 85.79 | 86.15 | 85.61 |
| ACT | 81.73 | 84.18 | 80.74 | 83.33 |
| Bitcoin-OTC | 88.83 | 91.34 | 88.11 | 90.44 |
| UCI | 82.56 | 86.85 | 84.32 | 87.88 |

## Reproduce

To support reproducibility, we provide [training logs and results for all 25 DySAT + DyAug runs (ZIP)](dysat-logs.zip).

### DySAT

```sh
python train.py --dataset collab --backbone dysat --dyaug-only --seeds 43 44 45 46 47 --threads 1
python train.py --dataset yelp --backbone dysat --dyaug-only --seeds 43 44 45 46 47 --threads 1
python train.py --dataset act --backbone dysat --dyaug-only --seeds 43 44 45 46 47 --threads 1
python train.py --dataset bitcoin --backbone dysat --dyaug-only --seeds 43 44 45 46 47 --threads 1
python train.py --dataset uci --backbone dysat --dyaug-only --seeds 43 44 45 46 47 --threads 1
```

### GCN+GRU

```sh
python train.py --dataset collab --backbone gcn_gru --dyaug-only --seeds 43 44 45 46 47 --threads 1
python train.py --dataset yelp --backbone gcn_gru --dyaug-only --seeds 43 44 45 46 47 --threads 1
python train.py --dataset act --backbone gcn_gru --dyaug-only --seeds 43 44 45 46 47 --threads 1
python train.py --dataset bitcoin --backbone gcn_gru --dyaug-only --seeds 43 44 45 46 47 --threads 1
python train.py --dataset uci --backbone gcn_gru --dyaug-only --seeds 43 44 45 46 47 --threads 1
```

<details>
<summary>Scores by seed · ROC-AUC / AP (%)</summary>

The per-seed console output uses fractions. Multiply by 100 to compare with these tables.

**DySAT**

| Dataset | 43 | 44 | 45 | 46 | 47 |
|:--------|---:|---:|---:|---:|---:|
| COLLAB | 97.35 / 97.57 | 97.35 / 97.57 | 97.36 / 97.56 | 97.40 / 97.61 | 97.41 / 97.61 |
| Yelp | 86.56 / 85.96 | 86.35 / 85.74 | 86.20 / 85.68 | 86.35 / 85.77 | 86.34 / 85.79 |
| ACT | 81.72 / 84.16 | 81.72 / 84.16 | 81.78 / 84.22 | 81.73 / 84.17 | 81.72 / 84.16 |
| Bitcoin-OTC | 87.42 / 90.06 | 88.58 / 91.22 | 89.44 / 91.91 | 87.78 / 90.41 | 90.93 / 93.12 |
| UCI | 81.80 / 86.50 | 80.85 / 85.73 | 82.56 / 87.05 | 83.23 / 87.30 | 84.38 / 87.67 |

**GCN+GRU**

| Dataset | 43 | 44 | 45 | 46 | 47 |
|:--------|---:|---:|---:|---:|---:|
| COLLAB | 97.37 / 97.59 | 97.34 / 97.56 | 97.38 / 97.58 | 97.32 / 97.55 | 97.33 / 97.53 |
| Yelp | 85.51 / 84.98 | 86.73 / 86.18 | 86.38 / 85.79 | 85.73 / 85.23 | 86.42 / 85.87 |
| ACT | 80.74 / 83.32 | 80.65 / 83.32 | 80.49 / 83.14 | 80.52 / 83.10 | 81.27 / 83.77 |
| Bitcoin-OTC | 88.23 / 90.36 | 87.82 / 90.20 | 87.78 / 90.19 | 88.86 / 91.26 | 87.85 / 90.19 |
| UCI | 83.21 / 87.54 | 85.06 / 88.41 | 84.25 / 87.63 | 84.93 / 88.24 | 84.14 / 87.58 |

</details>

## Data

- [DGIB](https://github.com/RingBDStack/DGIB/tree/00e7e6a2fe2e08f7030a1f3e536a54485c9f1356/data/original) · COLLAB, Yelp and ACT use the clean snapshots and supplied evaluation pairs.
- [Bitcoin-OTC](https://snap.stanford.edu/data/soc-sign-bitcoinotc.html) and [UCI CollegeMsg](https://snap.stanford.edu/data/CollegeMsg.html) · SNAP events are grouped into 21 and 13 equal-duration snapshots, respectively, with balanced negative sampling.
