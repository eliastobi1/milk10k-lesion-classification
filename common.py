from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

ROOT        = Path(__file__).resolve().parent
DATA        = ROOT / "data" / "milk10k"
IMAGES      = DATA / "images"
TRAIN_GT    = DATA / "supplements" / "training_gt.csv"
TRAIN_INPUT = DATA / "supplements" / "training_input.csv"
WEIGHTS     = ROOT / "weights" / "resnet18.pth"
SPLITS      = ROOT / "splits"
RESULTS     = ROOT / "results"
MODELS      = ROOT / "models"
for _d in (SPLITS, RESULTS, MODELS):
    _d.mkdir(exist_ok=True)

CLASSES = ["AKIEC", "BCC", "BEN_OTH", "BKL", "DF", "INF",
           "MAL_OTH", "MEL", "NV", "SCCKA", "VASC"]

IMG_SIZE = 224
eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def load_image(isic_id):
    return Image.open(IMAGES / f"{isic_id}.jpg").convert("RGB")

def load_split(name):
    return pd.read_csv(SPLITS / f"{name}.csv")


class LesionDataset(Dataset):
    def __init__(self, df):
        self.ids = df.isic_id.tolist()
        self.labels = df.label.tolist() if "label" in df.columns else [-1] * len(df)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return eval_tf(load_image(self.ids[i])), self.labels[i]


def make_resnet(n_classes=11, pretrained=True):
    if pretrained and WEIGHTS.exists():
        m = models.resnet18(weights=None)
        m.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    elif pretrained:
        m = models.resnet18(weights="DEFAULT")
    else:
        m = models.resnet18(weights=None)
    m.fc = nn.Linear(512, n_classes)
    return m


@torch.no_grad()
def resnet_features(df, batch=64):
    m = make_resnet(pretrained=True)
    m.fc = nn.Identity()
    m.eval()
    feats = []
    for x, _ in DataLoader(LesionDataset(df), batch_size=batch, num_workers=2):
        feats.append(m(x).numpy())
    return np.concatenate(feats), df.label.values
