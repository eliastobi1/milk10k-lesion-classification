import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import pandas as pd
from sklearn.model_selection import train_test_split
import common as C

gt   = pd.read_csv(C.TRAIN_GT)
meta = pd.read_csv(C.TRAIN_INPUT)
derm = meta[meta.image_type == "dermoscopic"]

gt["label"]      = gt[C.CLASSES].values.argmax(1)
gt["label_name"] = gt["label"].map(dict(enumerate(C.CLASSES)))

df = gt.merge(
    derm[["lesion_id", "isic_id", "sex", "skin_tone_class", "site", "age_approx"]],
    on="lesion_id", how="inner",
)[["lesion_id", "isic_id", "label", "label_name",
   "sex", "skin_tone_class", "site", "age_approx"]]

train, temp = train_test_split(df,   test_size=0.30, stratify=df.label,   random_state=42)
val,   test = train_test_split(temp, test_size=0.50, stratify=temp.label, random_state=42)

for name, part in [("train", train), ("val", val), ("test", test)]:
    part.to_csv(C.SPLITS / f"{name}.csv", index=False)

s = [set(p.lesion_id) for p in (train, val, test)]
assert s[0].isdisjoint(s[1]) and s[0].isdisjoint(s[2]) and s[1].isdisjoint(s[2])
print(f"train {len(train)}   val {len(val)}   test {len(test)}")
