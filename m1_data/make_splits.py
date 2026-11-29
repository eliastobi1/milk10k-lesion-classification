"""M1 - build a lesion-level train / val / test split with no leakage.

Why split by lesion (not by image): each lesion has two photos. If one photo
went to train and the other to test, the model could recognise the lesion
instead of learning the disease. So we split by lesion_id, and we use only the
dermoscopic photo (one per lesion) - which is also what the leaderboard scores.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))  # find common.py
import pandas as pd
from sklearn.model_selection import train_test_split
import common as C

# 1. load labels (1 row per lesion) and metadata (2 rows per lesion)
gt   = pd.read_csv(C.TRAIN_GT)
meta = pd.read_csv(C.TRAIN_INPUT)
derm = meta[meta.image_type == "dermoscopic"]          # keep 1 photo per lesion

# 2. turn the 11 one-hot columns into a single integer label 0..10
gt["label"]      = gt[C.CLASSES].values.argmax(1)
gt["label_name"] = gt["label"].map(dict(enumerate(C.CLASSES)))

# 3. join labels with the fields we need later (image id + demographics)
df = gt.merge(
    derm[["lesion_id", "isic_id", "sex", "skin_tone_class", "site", "age_approx"]],
    on="lesion_id", how="inner",
)[["lesion_id", "isic_id", "label", "label_name",
   "sex", "skin_tone_class", "site", "age_approx"]]

# 4. 70 / 15 / 15 split, stratified by class so rare classes land in every split
train, temp = train_test_split(df,   test_size=0.30, stratify=df.label,   random_state=42)
val,   test = train_test_split(temp, test_size=0.50, stratify=temp.label, random_state=42)

for name, part in [("train", train), ("val", val), ("test", test)]:
    part.to_csv(C.SPLITS / f"{name}.csv", index=False)

# 5. prove there is no leakage: the three lesion_id sets must be disjoint
s = [set(p.lesion_id) for p in (train, val, test)]
assert s[0].isdisjoint(s[1]) and s[0].isdisjoint(s[2]) and s[1].isdisjoint(s[2])
print("OK - no leakage: train/val/test share no lesion_id")
print(f"train {len(train)}   val {len(val)}   test {len(test)}   total {len(df)}")
print("\nclass counts per split:")
print(pd.concat({n: p.label_name.value_counts() for n, p in
                 [("train", train), ("val", val), ("test", test)]},
                axis=1).fillna(0).astype(int).loc[C.CLASSES])
