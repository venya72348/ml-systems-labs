"""Lab 11 task 1: accuracy of the Fashion-MNIST CNN on corrupted test images.

    python lab11/src/corruptions.py                 # baseline model
    python lab11/src/corruptions.py --model adv_ft  # any key of configs/lab11.yaml -> models
    python lab11/src/corruptions.py --force         # recompute (otherwise results/corruptions_<model>.csv is reused)

Corruptions (one at a time, on the 10k test set, result clipped to [0, 1]):
  Gaussian noise  x + N(0, sigma^2), fixed seed
  blur            PIL ImageFilter.GaussianBlur(radius) on the original uint8 images, then / 255
  brightness      x * factor
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter

from common import RES, accuracy, load_cfg, load_model, load_pixels, set_seed, test_uint8

LABEL = {"baseline": "baseline", "clean_ft": "clean fine-tuned", "adv_ft": "adversarially trained"}


def corrupted_sets(cfg, x):
    C = cfg["corruptions"]
    g = torch.Generator().manual_seed(C["noise_seed"])
    for s in C["noise_sigma"]:
        yield "gaussian_noise", "sigma", s, (x + s * torch.randn(x.shape, generator=g)).clamp(0, 1)
    u8, _ = test_uint8(cfg)
    for r in C["blur_radius"]:
        if r == 0:
            xb = torch.from_numpy(u8).float().div(255).unsqueeze(1)
        else:
            xb = np.stack([np.asarray(Image.fromarray(im).filter(ImageFilter.GaussianBlur(r))) for im in u8])
            xb = torch.from_numpy(xb).float().div(255).unsqueeze(1)
        yield "blur", "radius", r, xb.clamp(0, 1)
    for f in C["brightness"]:
        yield "brightness", "factor", f, (x * f).clamp(0, 1)


def run(cfg, key, force=False):
    out = RES / f"corruptions_{key}.csv"
    if out.exists() and not force:
        print(f"cached: {out.name}")
        return pd.read_csv(out)
    set_seed(cfg["seed"])
    model = load_model(cfg, key)
    x, y = load_pixels(cfg)["test"]
    rows = [{"model": key, "corruption": c, "param": p, "severity": v, "accuracy": accuracy(model, xc, y)}
            for c, p, v, xc in corrupted_sets(cfg, x)]
    df = pd.DataFrame(rows)
    RES.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    return df


def plot(dfs, path):
    titles = {"gaussian_noise": "Gaussian noise (sigma)", "blur": "Gaussian blur (radius, px)",
              "brightness": "Brightness (factor)"}
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for df in dfs:
        key = df["model"].iloc[0]
        for a, (c, t) in zip(ax, titles.items()):
            d = df[df.corruption == c]
            a.plot(d.severity, 100 * d.accuracy, "o-", label=LABEL.get(key, key))
            a.set_title(t); a.set_xlabel(t.split("(")[1].rstrip(")")); a.grid(alpha=0.3)
    ax[0].set_ylabel("test accuracy (%)")
    ax[0].legend()
    fig.suptitle("Fashion-MNIST CNN: accuracy vs corruption severity (10k test images)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="baseline")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg()
    df = run(cfg, a.model, a.force)
    dfs = [pd.read_csv(p) for k in ("baseline", "clean_ft", "adv_ft") if (p := RES / f"corruptions_{k}.csv").exists()]
    plot(dfs, RES / "corruptions.png")
