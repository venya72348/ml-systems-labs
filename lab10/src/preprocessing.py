"""Lab 10: input schema, preprocessing and validation, shared by the API, the tests and the drift monitor.

No torch import: the service only needs numpy + onnxruntime (small Docker image).
Schema: one 28 x 28 grayscale image, float32, normalised with the TRAINING constants
(x / 255 - mean) / std, mean 0.2860, std 0.3530 (configs/lab10.yaml, identical to Labs 3-9).
"""
from pathlib import Path

import numpy as np
import yaml

LAB_DIR = Path(__file__).resolve().parents[1]


def load_cfg():
    with open(LAB_DIR / "configs" / "lab10.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


class Schema:
    """Shape, normalisation constants and valid value range of one input image."""

    def __init__(self, cfg):
        s = cfg["schema"]
        self.h, self.w = s["height"], s["width"]
        self.mean, self.std = float(s["mean"]), float(s["std"])
        self.lo = (0.0 - self.mean) / self.std          # normalised value of a black pixel
        self.hi = (1.0 - self.mean) / self.std          # normalised value of a white pixel
        self.tol = float(s["range_tolerance"])
        self.classes = list(s["classes"])

    # ---- raw <-> normalised
    def normalize_raw(self, img):
        """Raw pixels (uint8 0..255, or float in [0, 1]) -> normalised float32 with the training constants."""
        a = np.asarray(img)
        a = a.astype(np.float32) / 255.0 if a.dtype == np.uint8 else a.astype(np.float32)
        return ((a - self.mean) / self.std).astype(np.float32)

    def denormalize(self, x):
        return np.asarray(x, dtype=np.float32) * self.std + self.mean

    # ---- validation (raises ValueError with a message the API returns as a 400)
    def validate(self, x):
        """Return a float32 array (1, 1, 28, 28) or raise ValueError explaining what is wrong."""
        try:
            a = np.asarray(x, dtype=np.float32)
        except (TypeError, ValueError) as e:
            raise ValueError(f"input must be numeric: {e}") from None
        if a.shape != (self.h, self.w):
            raise ValueError(f"expected shape ({self.h}, {self.w}), got {tuple(a.shape)}")
        if not np.isfinite(a).all():
            raise ValueError("input contains NaN or infinite values")
        lo, hi = float(a.min()), float(a.max())
        if lo < self.lo - self.tol or hi > self.hi + self.tol:
            raise ValueError(f"values must be normalised pixels in [{self.lo:.4f}, {self.hi:.4f}] "
                             f"((x/255 - {self.mean}) / {self.std}); got min {lo:.4f}, max {hi:.4f}")
        return a.reshape(1, 1, self.h, self.w)

    def pixel_histogram(self, a, bins):
        """Counts of normalised pixel values in `bins` equal bins over the valid range (for PSI)."""
        edges = np.linspace(self.lo - self.tol, self.hi + self.tol, bins + 1)
        return np.histogram(np.asarray(a).ravel(), bins=edges)[0]


def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)
