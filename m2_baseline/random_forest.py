"""M2 - a non-deep baseline: hand-made features + a Random Forest.

Idea: instead of letting a network learn features, we compute a dozen simple
numbers that describe each image's colour and texture, and feed those to a
Random Forest. It is fast, needs no GPU, and gives an honest floor the deep
models must beat. Metric is macro-F1 (same as the leaderboard).
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, classification_report
import joblib
import common as C

FEATURE_NAMES = ["R_mean","G_mean","B_mean","R_std","G_std","B_std",
                 "gray_mean","gray_std","dark_frac","bright_frac",
                 "edge_mean","colourfulness"]

def features(isic_id):
    """Turn one image into 12 simple, explainable numbers."""
    img = np.asarray(C.load_image(isic_id).resize((64, 64)), dtype=np.float32) / 255.0
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    gray = img.mean(axis=2)
    gx = np.abs(np.diff(gray, axis=1)).mean()      # texture: horizontal edges
    gy = np.abs(np.diff(gray, axis=0)).mean()      # texture: vertical edges
    return [r.mean(), g.mean(), b.mean(), r.std(), g.std(), b.std(),
            gray.mean(), gray.std(),
            (gray < 0.25).mean(),                  # how much is dark
            (gray > 0.75).mean(),                  # how much is bright
            (gx + gy) / 2,                         # overall edginess
            (img.max(axis=2) - img.min(axis=2)).mean()]  # colourfulness

def build_matrix(df):
    X = np.array([features(i) for i in df.isic_id], dtype=np.float32)
    return X, df.label.values

print("extracting features (this reads every image once)...")
Xtr, ytr = build_matrix(C.load_split("train"))
Xva, yva = build_matrix(C.load_split("val"))
Xte, yte = build_matrix(C.load_split("test"))

# class_weight='balanced' makes rare classes count more, which helps macro-F1
clf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                             random_state=42, n_jobs=-1)
clf.fit(Xtr, ytr)

val_f1  = f1_score(yva, clf.predict(Xva), average="macro", labels=range(11), zero_division=0)
test_f1 = f1_score(yte, clf.predict(Xte), average="macro", labels=range(11), zero_division=0)
print(f"\nRandom forest  |  val macro-F1 {val_f1:.3f}   test macro-F1 {test_f1:.3f}")
print("\nper-class on validation:")
print(classification_report(yva, clf.predict(Xva), target_names=C.CLASSES, zero_division=0))

joblib.dump(clf, C.MODELS / "m2_random_forest.joblib")
pd.DataFrame([{"model": "Random forest (M2)", "val_f1": val_f1, "test_f1": test_f1}]
             ).to_csv(C.RESULTS / "score_m2.csv", index=False)
print("saved model + score_m2.csv")
