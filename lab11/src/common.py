"""Lab 11 shared code: config, Fashion-MNIST in [0, 1] pixel space, the Lab 7 model wrapped so that
normalisation happens inside it, evaluation and a small JSON result cache.

Imported by the task scripts; not meant to be run directly.
"""
import importlib.util
import json
from pathlib import Path

import torch
import torch.nn as nn
import yaml

LAB_DIR = Path(__file__).resolve().parents[1]
ROOT = LAB_DIR.parent
RES = LAB_DIR / "results"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CPU = torch.device("cpu")

# ---- reuse the Lab 7 model family, data loader and seeding (nothing copied)
_spec = importlib.util.spec_from_file_location("lab07_common", ROOT / "lab07" / "src" / "common.py")
lab07 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lab07)
Net = lab07.Net
set_seed = lab07.set_seed


def load_cfg():
    with open(LAB_DIR / "configs" / "lab11.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cached(path, force=False):
    """The stored result, or None if it must be (re)computed (missing file or --force)."""
    p = Path(path)
    return None if force or not p.exists() else read_json(p)


# ---------------------------------------------------------------- data in pixel space
def load_pixels(cfg, device=CPU):
    """Lab 7 split (55k / 5k / 10k, seed 42), converted back to [0, 1] pixels: x = x_norm * std + mean.
    (Exact up to float rounding: the loader computed x_norm = (u8 / 255 - mean) / std.)"""
    d = lab07.load_data({"data": cfg["data"]}, device=device)
    m, s = cfg["data"]["mean"], cfg["data"]["std"]
    return {k: ((x * s + m).clamp_(0, 1), y) for k, (x, y) in d.items()}


def test_uint8(cfg):
    """The raw uint8 test images (for PIL blur), same order as load_pixels()['test']."""
    from torchvision import datasets
    te = datasets.FashionMNIST((LAB_DIR / cfg["data"]["root"]).resolve(), train=False, download=True)
    return te.data.numpy(), te.targets.clone()


# ---------------------------------------------------------------- model
class Normalized(nn.Module):
    """[0, 1] image in -> logits. Normalisation is the first op of the model, so attacks and
    corruptions operate on real pixel values and eps is in pixel units."""

    def __init__(self, net, mean, std):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(float(mean)))
        self.register_buffer("std", torch.tensor(float(std)))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def model_path(cfg, key):
    return (LAB_DIR / cfg["models"][key]).resolve()


def load_model(cfg, key, device=CPU):
    ck = torch.load(model_path(cfg, key), map_location="cpu")
    net = Net(ck["widths"])
    net.load_state_dict(ck["state_dict"])
    return Normalized(net, cfg["data"]["mean"], cfg["data"]["std"]).to(device).eval()


def save_model(model, path, info=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"widths": model.net.widths, "state_dict": model.net.state_dict(), "train_info": info or {}}, path)


@torch.no_grad()
def accuracy(model, x, y, bs=1000):
    model.eval()
    dev = next(model.parameters()).device
    correct = 0
    for i in range(0, len(x), bs):
        correct += (model(x[i:i + bs].to(dev)).argmax(1).cpu() == y[i:i + bs].cpu()).sum().item()
    return correct / len(x)
