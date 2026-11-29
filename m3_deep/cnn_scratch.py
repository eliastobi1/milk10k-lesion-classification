"""M3 (part B) - a small CNN trained from scratch (no pretraining).

This is the "learn the features ourselves" model: a few convolution blocks
trained only on MILK10k. It shows what you get WITHOUT ImageNet knowledge, so
the report can compare: hand-made features (M2) vs learn-from-scratch (here) vs
transfer learning (ResNet). Same split, same macro-F1 metric.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
import common as C

torch.manual_seed(0)

class SmallCNN(nn.Module):
    """4 conv blocks (each: conv -> normalise -> relu -> halve size) + 1 linear."""
    def __init__(self, n_classes=11):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                                 nn.ReLU(), nn.MaxPool2d(2))
        self.body = nn.Sequential(block(3, 16), block(16, 32), block(32, 64),
                                  block(64, 64), nn.AdaptiveAvgPool2d(1))
        self.head = nn.Linear(64, n_classes)

    def forward(self, x):
        return self.head(self.body(x).flatten(1))

train_df, val_df, test_df = C.load_split("train"), C.load_split("val"), C.load_split("test")
train_loader = DataLoader(C.LesionDataset(train_df), batch_size=64, shuffle=True, num_workers=2)
val_loader   = DataLoader(C.LesionDataset(val_df),   batch_size=64, num_workers=2)
test_loader  = DataLoader(C.LesionDataset(test_df),  batch_size=64, num_workers=2)

counts = np.bincount(train_df.label, minlength=11)
weight = torch.tensor(counts.sum() / (11 * np.maximum(counts, 1)), dtype=torch.float32)
net = SmallCNN()
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
lossf = nn.CrossEntropyLoss(weight=weight)

@torch.no_grad()
def evaluate(loader):
    net.eval(); preds, ys = [], []
    for x, y in loader:
        preds.append(net(x).argmax(1).numpy()); ys.append(np.array(y))
    p, t = np.concatenate(preds), np.concatenate(ys)
    return f1_score(t, p, average="macro", labels=range(11), zero_division=0)

best_val, best_state = -1, None
for epoch in range(1, 7):
    net.train()
    for x, y in train_loader:
        opt.zero_grad(); loss = lossf(net(x), y); loss.backward(); opt.step()
    vf1 = evaluate(val_loader)
    print(f"epoch {epoch}  val macro-F1 {vf1:.3f}")
    if vf1 > best_val:                          # keep the epoch that was best on val
        best_val, best_state = vf1, {k: v.clone() for k, v in net.state_dict().items()}

net.load_state_dict(best_state)
val_f1, test_f1 = evaluate(val_loader), evaluate(test_loader)
print(f"\nCNN from scratch (best epoch)  |  val macro-F1 {val_f1:.3f}   test macro-F1 {test_f1:.3f}")

torch.save(best_state, C.MODELS / "cnn_scratch.pt")
pd.DataFrame([{"model": "CNN from scratch (M3)", "val_f1": val_f1, "test_f1": test_f1}]
             ).to_csv(C.RESULTS / "score_m3_cnn.csv", index=False)
print("saved cnn_scratch.pt + score_m3_cnn.csv")
