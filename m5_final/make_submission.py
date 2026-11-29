"""M5 - build submission.csv for the official MILK10k leaderboard.

One row per lesion (479), 11 probabilities each, header in the exact order the
organisers expect. Uses the dermoscopic image of each test lesion and the same
transform as validation. Runs the 4 format checks from the brief before saving.

Usage:
    python make_submission.py                 # uses ../data/test/...
    python make_submission.py <TEST_DIR> <TEST_METADATA.csv>
"""
import sys
from pathlib import Path
_HERE = Path(__file__).resolve().parent
sys.path.append(str(_HERE.parent))   # for common.py
sys.path.append(str(_HERE))          # for predict.py (works even under python -I)
import pandas as pd
import torch
from PIL import Image
import common as C
from predict import load_model

TEST_DIR  = Path(sys.argv[1]) if len(sys.argv) > 1 else C.ROOT / "data/test/MILK10k_Test_Input"
TEST_META = Path(sys.argv[2]) if len(sys.argv) > 2 else C.ROOT / "data/test/MILK10k_Test_Metadata.csv"

meta = pd.read_csv(TEST_META)
derm = meta[meta.image_type == "dermoscopic"]          # 479 rows, one per lesion
model = load_model()

rows = []
for lesion, isic in zip(derm.lesion_id, derm.isic_id):
    img = Image.open(TEST_DIR / lesion / f"{isic}.jpg").convert("RGB")
    x = C.eval_tf(img).unsqueeze(0)
    with torch.no_grad():
        p = torch.softmax(model(x), 1)[0].tolist()
    rows.append([lesion] + p)

sub = pd.DataFrame(rows, columns=["lesion"] + C.CLASSES)
out = Path(__file__).resolve().parent / "submission.csv"
sub.to_csv(out, index=False)

# --- the 4 checks from the brief: if they pass, the file is ready to upload ---
assert list(sub.columns) == ["lesion"] + C.CLASSES
assert len(sub) == 479 and sub.lesion.is_unique
assert sub[C.CLASSES].isna().sum().sum() == 0
assert ((sub[C.CLASSES] >= 0) & (sub[C.CLASSES] <= 1)).all().all()
print(f"submission.csv OK - {sub.shape[0]} rows, {sub.shape[1]} cols -> {out}")
print(sub.head(3).round(3).to_string(index=False))
