"""M4 - pick the best model, test it ONCE, and look at where it fails.

Best model is chosen by validation macro-F1 (ResNet-18). We then report the
test score a single time (no tuning on test) and produce:
  1. a confusion matrix,
  2. a few real misclassified images,
  3. a fairness check: macro-F1 per sex and per skin-tone group,
  4. the final scoreboard (all models, same split, same metric).
"""
import sys, glob
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, confusion_matrix
import common as C

# load the chosen model and reuse the cached features for fast prediction
model = C.make_resnet(11, pretrained=True)
model.load_state_dict(torch.load(C.MODELS / "resnet18_11class.pt", map_location="cpu"))
model.eval()
fc = model.fc

def predict(split):
    d = np.load(C.MODELS / f"feat_{split}.npz")
    with torch.no_grad():
        p = torch.softmax(fc(torch.tensor(d["X"])), 1).numpy()
    return p, d["y"]

pv, yv = predict("val")
pt, yt = predict("test")
pred = pt.argmax(1)
mf = lambda y, p: f1_score(y, p, average="macro", labels=range(11), zero_division=0)
print(f"chosen: ResNet-18 | val {mf(yv, pv.argmax(1)):.3f} | test {mf(yt, pred):.3f} (reported once)")

# 1. confusion matrix on test
cm = confusion_matrix(yt, pred, labels=range(11))
fig, ax = plt.subplots(figsize=(7, 6))
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(11)); ax.set_xticklabels(C.CLASSES, rotation=45, ha="right")
ax.set_yticks(range(11)); ax.set_yticklabels(C.CLASSES)
for i in range(11):
    for j in range(11):
        if cm[i, j]:
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8)
ax.set_xlabel("predicted"); ax.set_ylabel("true")
ax.set_title("ResNet-18 confusion matrix (test)")
plt.tight_layout(); plt.savefig(C.RESULTS / "confusion_matrix.png", dpi=130); plt.close()

# 2. a few real misclassified images
test_df = C.load_split("test").reset_index(drop=True)
wrong = np.where(pred != yt)[0][:8]
fig, axes = plt.subplots(2, 4, figsize=(12, 6))
for ax, idx in zip(axes.ravel(), wrong):
    ax.imshow(C.load_image(test_df.iloc[idx].isic_id)); ax.axis("off")
    ax.set_title(f"true {C.CLASSES[yt[idx]]}\npred {C.CLASSES[pred[idx]]}", fontsize=9)
plt.tight_layout(); plt.savefig(C.RESULTS / "misclassified.png", dpi=120); plt.close()

# 3. fairness: macro-F1 within each group (small groups flagged by n)
def group_f1(col):
    rows = []
    for g, sub in test_df.groupby(col):
        idx = sub.index.values
        rows.append({col: g, "n": len(idx),
                     "macro_f1": round(mf(yt[idx], pred[idx]), 3)})
    return pd.DataFrame(rows)

sex_tbl, skin_tbl = group_f1("sex"), group_f1("skin_tone_class")
sex_tbl.to_csv(C.RESULTS / "fairness_sex.csv", index=False)
skin_tbl.to_csv(C.RESULTS / "fairness_skin.csv", index=False)
print("\nfairness by sex:\n", sex_tbl.to_string(index=False))
print("\nfairness by skin_tone_class (1=lightest .. 5=darkest):\n", skin_tbl.to_string(index=False))

# 4. final scoreboard
score = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(C.RESULTS / "score_*.csv")))],
                  ignore_index=True)
order = {"Random forest (M2)": 0, "CNN from scratch (M3)": 1, "ResNet-18 (M3)": 2}
score = score.sort_values("model", key=lambda s: s.map(order)).reset_index(drop=True)
score.to_csv(C.RESULTS / "scoreboard.csv", index=False)
print("\nSCOREBOARD (same test split, macro-F1):\n", score.round(3).to_string(index=False))
print("\nsaved confusion_matrix.png, misclassified.png, fairness_*.csv, scoreboard.csv")
