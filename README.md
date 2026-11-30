# MILK10k Lesion Classification — Individual Project

A complete, honest computer-vision pipeline for the MILK10k skin-lesion dataset:
data → lesion-level splits → models → evaluation → official leaderboard submission.
One label per lesion, 11 classes, scored by **macro-F1**.

> The goal is not the highest accuracy number. It is a defensible, honestly
> evaluated, responsibly communicated pipeline.

## Results (same test split, macro-F1)

| Model | Val F1 | Test F1 |
|---|---|---|
| Random forest (M2) | 0.228 | 0.225 |
| CNN from scratch (M3) | 0.202 | 0.190 |
| **ResNet-18 transfer (M3) — chosen** | **0.318** | **0.296** |

Takeaway: on this small, imbalanced dataset, **transfer learning clearly beats
both a hand-feature baseline and a CNN trained from scratch.** Learning features
from scratch did not even beat the simple Random Forest.

## Repo structure

```
.
├── common.py              # shared settings: classes, paths, transform, model, dataset
├── m1_data/make_splits.py        # lesion-level train/val/test split (no leakage)
├── m2_baseline/random_forest.py  # hand-made features + Random Forest
├── m3_deep/cnn_scratch.py        # small CNN trained from scratch
├── m3_deep/resnet18_transfer.py  # ResNet-18 frozen body + new 11-class layer
├── m4_best_model/analyze.py      # confusion matrix, misclassified images, fairness, scoreboard
├── m5_final/predict.py           # predict(image_path) -> 11 probabilities
├── m5_final/make_submission.py   # builds submission.csv (passes the 4 format checks)
├── m5_final/submission.csv       # 479 rows x 12 cols -> uploaded to ISIC
├── splits/                # train.csv / val.csv / test.csv
├── results/               # scoreboard.csv, confusion_matrix.png, misclassified.png, fairness_*.csv
├── model_card.md
├── report.pdf             # final report (submitted)
└── report.md              # source of report.pdf
```

> `data/`, `weights/` and `models/*.pt` are **not** in git (too large / CC-BY-NC data).
> See setup below.

## Setup

1. **Data** — download from the ISIC MILK10k page and unzip so you have:
   `data/milk10k/images/`, `data/milk10k/supplements/training_gt.csv`,
   `data/milk10k/supplements/training_input.csv`.
   Put the blind test set under `data/test/MILK10k_Test_Input/` and
   `data/test/MILK10k_Test_Metadata.csv`.
2. **ImageNet weights** — either place `weights/resnet18.pth`
   (torchvision's `resnet18-f37072fd.pth`), or just run online: the code
   downloads them automatically if the file is missing.
3. **Install:** `pip install torch torchvision scikit-learn pandas pillow matplotlib joblib`

## Run the whole pipeline

```bash
python m1_data/make_splits.py          # build the split
python m2_baseline/random_forest.py    # baseline
python m3_deep/resnet18_transfer.py    # transfer model (caches features)
python m3_deep/cnn_scratch.py          # from-scratch CNN
python m4_best_model/analyze.py        # analysis + scoreboard
python m5_final/make_submission.py     # submission.csv
```

Everything runs on CPU. The split uses a fixed seed (42), so results reproduce.

## Data citation (CC-BY-NC, non-commercial)

- MILK study team. *MILK10k*. ISIC Archive, 2025. doi:10.34970/648456
- MILK study team. *MILK10k Benchmark*. ISIC Archive, 2025. doi:10.34970/262082
- Tschandl P, et al. *MILK10k: A Hierarchical Multimodal Imaging-Learning Toolkit…*
  J Invest Dermatol. 2026;146(2):357-364. doi:10.1016/j.jid.2025.06.1594

Pretrained weights: torchvision ResNet-18 (ImageNet). No external data used for training.
