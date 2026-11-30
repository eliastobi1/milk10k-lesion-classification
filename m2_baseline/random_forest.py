import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
import joblib
import common as C

def features(isic_id):
    img = np.asarray(C.load_image(isic_id).resize((64, 64)), dtype=np.float32) / 255.0
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    gray = img.mean(axis=2)
    gx = np.abs(np.diff(gray, axis=1)).mean()
    gy = np.abs(np.diff(gray, axis=0)).mean()
    return [r.mean(), g.mean(), b.mean(), r.std(), g.std(), b.std(),
            gray.mean(), gray.std(),
            (gray < 0.25).mean(),
            (gray > 0.75).mean(),
            (gx + gy) / 2,
            (img.max(axis=2) - img.min(axis=2)).mean()]

def build_matrix(df):
    X = np.array([features(i) for i in df.isic_id], dtype=np.float32)
    return X, df.label.values

Xtr, ytr = build_matrix(C.load_split("train"))
Xva, yva = build_matrix(C.load_split("val"))
Xte, yte = build_matrix(C.load_split("test"))

clf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                             random_state=42, n_jobs=-1)
clf.fit(Xtr, ytr)

val_f1  = f1_score(yva, clf.predict(Xva), average="macro", labels=range(11), zero_division=0)
test_f1 = f1_score(yte, clf.predict(Xte), average="macro", labels=range(11), zero_division=0)
print(f"val {val_f1:.3f}  test {test_f1:.3f}")

joblib.dump(clf, C.MODELS / "m2_random_forest.joblib")
pd.DataFrame([{"model": "Random forest (M2)", "val_f1": val_f1, "test_f1": test_f1}]
             ).to_csv(C.RESULTS / "score_m2.csv", index=False)
