"""Shared settings and helpers for the MILK10k project.

Deliberately small: just the constants and the few functions that every
milestone reuses, so the per-milestone scripts stay short and readable.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

# --- paths (everything is relative to this file, which sits at the repo root) ---
ROOT        = Path(__file__).resolve().parent
DATA        = ROOT / "data" / "milk10k"
IMAGES      = DATA / "images"
TRAIN_GT    = DATA / "supplements" / "training_gt.csv"      # labels, 1 row per lesion
TRAIN_INPUT = DATA / "supplements" / "training_input.csv"   # metadata, 2 rows per lesion
WEIGHTS     = ROOT / "weights" / "resnet18.pth"             # ImageNet weights (offline)
SPLITS      = ROOT / "splits"
RESULTS     = ROOT / "results"
MODELS      = ROOT / "models"
for _d in (SPLITS, RESULTS, MODELS):
    _d.mkdir(exist_ok=True)

# --- the 11 classes, in the EXACT order the leaderboard expects ---
CLASSES = ["AKIEC", "BCC", "BEN_OTH", "BKL", "DF", "INF",
           "MAL_OTH", "MEL", "NV", "SCCKA", "VASC"]

# --- image preprocessing: the SAME transform for train, val, test and submission ---
# Using one transform everywhere avoids "train/serve skew" (the model seeing
# differently-prepared images at prediction time than during training).
# ImageNet mean/std because the ResNet-18 weights were trained on ImageNet.
IMG_SIZE = 224
eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def load_image(isic_id):
    """Open one image as RGB, given its ISIC id (file is images/<isic_id>.jpg)."""
    return Image.open(IMAGES / f"{isic_id}.jpg").convert("RGB")

def load_split(name):
    """Load a split csv: name is 'train', 'val' or 'test'."""
    return pd.read_csv(SPLITS / f"{name}.csv")


# --- shared PyTorch pieces (used by M3, M4 and M5) ---

class LesionDataset(Dataset):
    """Yields (image_tensor, label) for a split dataframe. label is -1 if unknown."""
    def __init__(self, df):
        self.ids = df.isic_id.tolist()
        self.labels = df.label.tolist() if "label" in df.columns else [-1] * len(df)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return eval_tf(load_image(self.ids[i])), self.labels[i]


def make_resnet(n_classes=11, pretrained=True):
    """ResNet-18 with its final layer replaced by an n_classes output.

    The body already knows how to see edges, colours and textures (from
    ImageNet); we only put a new, untrained final layer on top for our classes.
    """
    if pretrained and WEIGHTS.exists():
        m = models.resnet18(weights=None)                 # use the offline weights file
        m.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    elif pretrained:
        m = models.resnet18(weights="DEFAULT")            # else download them (needs internet)
    else:
        m = models.resnet18(weights=None)
    m.fc = nn.Linear(512, n_classes)
    return m


@torch.no_grad()
def resnet_features(df, batch=64):
    """Run the FROZEN ResNet-18 body over a split and return (N, 512) features."""
    m = make_resnet(pretrained=True)
    m.fc = nn.Identity()            # drop the classifier: keep the 512 features
    m.eval()
    feats = []
    for x, _ in DataLoader(LesionDataset(df), batch_size=batch, num_workers=2):
        feats.append(m(x).numpy())
    return np.concatenate(feats), df.label.values

