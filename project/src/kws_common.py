"""KWS project shared code: config, labels, log-mel front-end, DS-CNN model, datasets, latency.

Imported by data_pipeline.py and train.py; not meant to be run directly.
"""
import json
import os
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchaudio
import yaml

PROJ = Path(__file__).resolve().parents[1]
RES = PROJ / "results"
MODELS = PROJ / "models"


def load_cfg():
    """project/configs/kws.yaml; KWS_CFG=<yaml> overrides keys (used for a synthetic smoke test)."""
    with open(PROJ / "configs" / "kws.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if os.environ.get("KWS_CFG"):
        with open(os.environ["KWS_CFG"], encoding="utf-8") as f:
            for sec, vals in yaml.safe_load(f).items():
                cfg[sec].update(vals) if isinstance(vals, dict) else cfg.__setitem__(sec, vals)
    return cfg


def path(cfg, key):
    return (PROJ / cfg["dataset"][key]).resolve()


def labels(cfg):
    """12 classes: 10 keywords, then '_silence_', '_unknown_'."""
    return list(cfg["dataset"]["keywords"]) + ["_silence_", "_unknown_"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(obj, p):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- model
class LogMel(nn.Module):
    """raw 16 kHz waveform (B, 16000) -> normalised log-mel (B, 1, n_mels, 101).

    Part of the model, so the measured latency includes feature extraction (proposal constraint)."""

    def __init__(self, cfg, mean=0.0, std=1.0):
        super().__init__()
        f = cfg["features"]
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=cfg["dataset"]["sample_rate"], n_fft=f["n_fft"], win_length=f["n_fft"],
            hop_length=f["hop"], f_min=f["f_min"], f_max=f["f_max"], n_mels=f["n_mels"], power=2.0)
        self.register_buffer("mean", torch.tensor(float(mean)))
        self.register_buffer("std", torch.tensor(float(std)))

    def forward(self, wav):
        x = torch.log(self.mel(wav.float()) + 1e-6)
        return ((x - self.mean) / self.std).unsqueeze(1)


class DSBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.dw = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.pw = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU())

    def forward(self, x):
        return self.pw(self.dw(x))


class DSCNN(nn.Module):
    """DS-CNN (Zhang et al., 'Hello Edge', 2017), S-size: conv 10x4/2 + N depthwise-separable blocks."""

    def __init__(self, n_classes, c=64, blocks=4, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, c, (10, 4), stride=(2, 2), padding=(5, 1), bias=False),
                                  nn.BatchNorm2d(c), nn.ReLU())
        self.blocks = nn.Sequential(*[DSBlock(c) for _ in range(blocks)])
        self.head = nn.Sequential(nn.Dropout(dropout), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, n_classes))

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))


class KWS(nn.Module):
    def __init__(self, cfg, mean=0.0, std=1.0):
        super().__init__()
        m = cfg["model"]
        self.frontend = LogMel(cfg, mean, std)
        self.net = DSCNN(len(labels(cfg)), m["channels"], m["blocks"], m["dropout"])

    def forward(self, wav):
        return self.net(self.frontend(wav))


def n_params(model):
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------- data
class ClipDataset(torch.utils.data.Dataset):
    """int16 memmap (N, 16000) + labels. The memmap is opened lazily inside each DataLoader worker
    (nothing large is pickled to the spawned Windows workers). Train-time augmentation: random
    time shift and background-noise mixing (noise from the TRAIN region of the noise files only)."""

    def __init__(self, proc_dir, split, cfg=None, augment=False):
        self.dir, self.split, self.augment = Path(proc_dir), split, augment
        self.y = np.load(self.dir / f"{split}_y.npy")
        self.x = None
        self.noise = None
        if augment:
            a = cfg["augment"]
            self.shift = int(cfg["dataset"]["sample_rate"] * a["time_shift_ms"] / 1000)
            self.p_noise, self.g_max = a["noise_prob"], a["noise_gain_max"]
            # hardening (HARDENING.md), off unless set: noise mixed at an SNR drawn from snr_db [lo, hi]
            # instead of a fixed gain range, and a random volume gain (log-uniform in gain_range, prob gain_prob)
            self.snr = a.get("snr_db")
            self.gain_range, self.p_gain = a.get("gain_range"), a.get("gain_prob", 0.0)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        if self.x is None:
            self.x = np.load(self.dir / f"{self.split}_x.npy", mmap_mode="r")
            if self.augment:
                self.noise = np.load(self.dir / "noise_train.npy", mmap_mode="r")
        w = self.x[i].astype(np.float32) / 32768.0
        if self.augment:
            s = np.random.randint(-self.shift, self.shift + 1)
            if s:
                w = np.roll(w, s)
                if s > 0:
                    w[:s] = 0
                else:
                    w[s:] = 0
            if self.gain_range and np.random.rand() < self.p_gain:
                lo, hi = np.log(self.gain_range[0]), np.log(self.gain_range[1])
                w = w * float(np.exp(np.random.uniform(lo, hi)))
            if np.random.rand() < self.p_noise:
                j = np.random.randint(0, len(self.noise) - len(w))
                nz = self.noise[j:j + len(w)]
                if self.snr:
                    ps, pn = float(np.mean(w ** 2)) + 1e-10, float(np.mean(nz ** 2)) + 1e-10
                    w = w + np.sqrt(ps / pn / 10 ** (np.random.uniform(*self.snr) / 10)) * nz
                else:
                    w = w + np.random.uniform(0, self.g_max) * nz
            w = np.clip(w, -1.0, 1.0)
        return torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)), int(self.y[i])


def worker_init(wid):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


# ---------------------------------------------------------------- latency
def time_fn(fn, warmup, runs):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": statistics.median(ts), "p90_ms": float(np.percentile(ts, 90))}
