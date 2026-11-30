import sys
from pathlib import Path
_HERE = Path(__file__).resolve().parent
sys.path.append(str(_HERE.parent))
sys.path.append(str(_HERE))
import pandas as pd
import torch
from PIL import Image
import common as C
from predict import load_model

TEST_DIR  = Path(sys.argv[1]) if len(sys.argv) > 1 else C.ROOT / "data/test/MILK10k_Test_Input"
TEST_META = Path(sys.argv[2]) if len(sys.argv) > 2 else C.ROOT / "data/test/MILK10k_Test_Metadata.csv"

meta = pd.read_csv(TEST_META)
derm = meta[meta.image_type == "dermoscopic"]
model = load_model()

rows = []
for lesion, isic in zip(derm.lesion_id, derm.isic_id):
    img = Image.open(TEST_DIR / lesion / f"{isic}.jpg").convert("RGB")
    flip = img.transpose(Image.FLIP_LEFT_RIGHT)
    with torch.no_grad():
        p1 = torch.softmax(model(C.eval_tf(img).unsqueeze(0)), 1)[0]
        p2 = torch.softmax(model(C.eval_tf(flip).unsqueeze(0)), 1)[0]
    avg = ((p1 + p2) / 2).tolist()
    rows.append([lesion] + avg)

sub = pd.DataFrame(rows, columns=["lesion_id"] + C.CLASSES)
out = Path(__file__).resolve().parent / "submission.csv"
sub.to_csv(out, index=False)

assert list(sub.columns) == ["lesion_id"] + C.CLASSES
assert len(sub) == 479 and sub.lesion_id.is_unique
assert sub[C.CLASSES].isna().sum().sum() == 0
assert ((sub[C.CLASSES] >= 0) & (sub[C.CLASSES] <= 1)).all().all()
print(f"ok: {sub.shape[0]} rows -> {out}")
