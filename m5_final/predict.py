"""M5 - predict(image_path): the single-image prediction function.

Loads the chosen 11-class ResNet-18 and applies EXACTLY the validation
transform (common.eval_tf), so a new image is prepared the same way the model
was trained - no train/serve skew. Returns 11 probabilities in CLASSES order.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import torch
from PIL import Image
import common as C

_MODEL = None

def load_model():
    m = C.make_resnet(11, pretrained=True)
    m.load_state_dict(torch.load(C.MODELS / "resnet18_11class.pt", map_location="cpu"))
    m.eval()
    return m

def predict(image_path):
    """Return an 11-length probability vector (CLASSES order) for one image."""
    global _MODEL
    if _MODEL is None:
        _MODEL = load_model()
    x = C.eval_tf(Image.open(image_path).convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        return torch.softmax(_MODEL(x), 1)[0].numpy()

if __name__ == "__main__":
    # quick demo on one test-split image so you can see it works
    row = C.load_split("test").iloc[0]
    p = predict(C.IMAGES / f"{row.isic_id}.jpg")
    top = int(p.argmax())
    print(f"{row.isic_id}: predicted {C.CLASSES[top]} ({p[top]:.2f}), true {row.label_name}")
