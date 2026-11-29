"""M3 (part A) - ResNet-18 transfer learning (frozen body + new last layer).

Transfer learning in one sentence: keep everything ResNet-18 already learned
from ImageNet, freeze it, and train only a new final layer for our 11 classes.
Speed trick: a frozen body always gives the same 512 numbers for an image, so
we compute those once (and cache them), then train just the last layer on them.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, classification_report
import common as C

torch.manual_seed(0)

def get_features(split):
    """Return cached 512-d ResNet features for a split, computing them once."""
    cache = C.MODELS / f"feat_{split}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["X"], d["y"]
    print(f"  computing ResNet features for {split} ...")
    X, y = C.resnet_features(C.load_split(split))
    np.savez(cache, X=X, y=y)
    return X, y

Xtr, ytr = get_features("train")
Xva, yva = get_features("val")
Xte, yte = get_features("test")

# rare classes get a bigger weight so macro-F1 does not ignore them
counts = np.bincount(ytr, minlength=11)
weight = torch.tensor(counts.sum() / (11 * np.maximum(counts, 1)), dtype=torch.float32)

head = nn.Linear(512, 11)                       # the only thing we train
opt  = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
lossf = nn.CrossEntropyLoss(weight=weight)
Xtr_t, ytr_t = torch.tensor(Xtr), torch.tensor(ytr)

for step in range(300):                         # full-batch steps on 512-d features = fast
    head.train(); opt.zero_grad()
    loss = lossf(head(Xtr_t), ytr_t)
    loss.backward(); opt.step()

def macro_f1(X, y):
    pred = head(torch.tensor(X)).argmax(1).numpy()
    return f1_score(y, pred, average="macro", labels=range(11), zero_division=0)

val_f1, test_f1 = macro_f1(Xva, yva), macro_f1(Xte, yte)
print(f"\nResNet-18 (frozen + head)  |  val macro-F1 {val_f1:.3f}   test macro-F1 {test_f1:.3f}")
print("\nper-class on validation:")
print(classification_report(yva, head(torch.tensor(Xva)).argmax(1).numpy(),
                            target_names=C.CLASSES, zero_division=0))

# save the FULL model (frozen body + our trained last layer) for M4 / M5
model = C.make_resnet(n_classes=11, pretrained=True)
model.fc.load_state_dict(head.state_dict())
torch.save(model.state_dict(), C.MODELS / "resnet18_11class.pt")
pd.DataFrame([{"model": "ResNet-18 (M3)", "val_f1": val_f1, "test_f1": test_f1}]
             ).to_csv(C.RESULTS / "score_m3_resnet.csv", index=False)
print("saved resnet18_11class.pt + score_m3_resnet.csv")
