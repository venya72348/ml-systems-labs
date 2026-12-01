"""Lab 8 shared code: config, data, model loading (reused from Lab 7), CPU evaluation,
latency protocol, on-disk size, hardware info and a small JSON result cache.

Every latency / accuracy number in Lab 8 goes through the functions in this file, so the
FP32, int8 and ONNX Runtime variants are measured with exactly the same protocol.
Imported by the task scripts; not meant to be run directly.
"""
import importlib.util
import json
import platform
import random
import statistics
import time
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.nn.functional as F
import yaml

LAB_DIR = Path(__file__).resolve().parents[1]
ROOT = LAB_DIR.parent
RES = LAB_DIR / "results"
VAR_DIR = RES / "variants"          # one JSON per measured variant (cache)
QMODELS = RES / "models"            # saved state_dicts of every variant (sizes are measured on these files)

# ---- reuse the Lab 7 model family and data loader (single source of truth, nothing copied)
_spec = importlib.util.spec_from_file_location("lab07_common", ROOT / "lab07" / "src" / "common.py")
lab07 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lab07)
Net = lab07.Net
n_params = lab07.n_params

CPU = torch.device("cpu")


def load_cfg():
    with open(LAB_DIR / "configs" / "lab08.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def setup_cpu(cfg):
    """All Lab 8 measurements run on the CPU: physical-core thread count + quantized engine."""
    torch.set_num_threads(cfg["latency"]["threads"])
    torch.backends.quantized.engine = cfg["quant"]["engine"]
    return torch.backends.quantized.engine


def hardware_info():
    info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_logical": psutil.cpu_count(),
        "cpu_physical": psutil.cpu_count(logical=False),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "quantized_engine": torch.backends.quantized.engine,
        "supported_engines": torch.backends.quantized.supported_engines,
    }
    try:
        import onnx
        import onnxruntime as ort
        info.update(onnx=onnx.__version__, onnxruntime=ort.__version__,
                    ort_providers=ort.get_available_providers())
    except ImportError:
        pass
    return info


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- cache
def cached(name):
    """Stored metrics of a variant, or None if it was never measured (delete the JSON to redo)."""
    p = VAR_DIR / f"{name}.json"
    return read_json(p) if p.exists() else None


def store(name, rec):
    save_json(rec, VAR_DIR / f"{name}.json")
    return rec


# ---------------------------------------------------------------- data / models
def load_data(cfg):
    """Fashion-MNIST as normalised CPU tensors (Lab 7 loader, same 55k/5k/10k split).

    The whole set (~190 MB) is pre-loaded once. Lab 6 showed that the per-sample PIL decode in a
    DataLoader was a large part of the epoch, so plain tensor slicing is the fastest path here
    (no DataLoader workers needed for evaluation)."""
    return lab07.load_data({"data": cfg["data"]}, device=CPU)


def model_path(cfg, key):
    return (LAB_DIR / cfg["models"][key]).resolve()


def load_fp32(cfg, key):
    ck = torch.load(model_path(cfg, key), map_location=CPU)
    m = Net(ck["widths"])
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def calibration_set(cfg, xtr):
    """cfg['quant']['calib_size'] random training images, fixed seed."""
    g = torch.Generator().manual_seed(cfg["quant"]["calib_seed"])
    idx = torch.randperm(len(xtr), generator=g)[: cfg["quant"]["calib_size"]]
    return xtr[idx], idx


# ---------------------------------------------------------------- evaluation
@torch.inference_mode()
def evaluate(model, x, y, bs=1000):
    """Top-1 accuracy and mean CE loss on the CPU."""
    model.eval()
    correct, loss = 0, 0.0
    for i in range(0, len(x), bs):
        out = model(x[i:i + bs])
        loss += F.cross_entropy(out, y[i:i + bs], reduction="sum").item()
        correct += (out.argmax(1) == y[i:i + bs]).sum().item()
    return correct / len(x), loss / len(x)


def evaluate_fn(predict, x, y, bs=1000):
    """Accuracy for any callable batch -> logits (used for ONNX Runtime sessions)."""
    correct = 0
    for i in range(0, len(x), bs):
        out = torch.as_tensor(predict(x[i:i + bs]))
        correct += (out.argmax(1) == y[i:i + bs]).sum().item()
    return correct / len(x)


# ---------------------------------------------------------------- latency / size
def time_fn(fn, warmup, runs):
    """`warmup` untimed calls, then `runs` timed calls; median (+ p90, min) in ms."""
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": statistics.median(ts), "p90_ms": float(np.percentile(ts, 90)), "min_ms": min(ts)}


def _inputs(cfg):
    L = cfg["latency"]
    return [("b1", torch.randn(1, 1, 28, 28, generator=torch.Generator().manual_seed(0))),
            ("bbig", torch.randn(L["big_batch"], 1, 28, 28, generator=torch.Generator().manual_seed(0)))]


def torch_latency(model, cfg):
    """CPU latency of a PyTorch module at batch 1 and at the typical batch."""
    L = cfg["latency"]
    model.eval()
    out = {}
    with torch.inference_mode():
        for tag, x in _inputs(cfg):
            r = time_fn(lambda: model(x), L["warmup"], L["runs"])
            out[f"latency_{tag}_ms"], out[f"latency_{tag}_p90_ms"] = r["median_ms"], r["p90_ms"]
    return out


def ort_latency(sess, cfg):
    """Same protocol and inputs as torch_latency, for an onnxruntime.InferenceSession."""
    L = cfg["latency"]
    name = sess.get_inputs()[0].name
    out = {}
    for tag, x in _inputs(cfg):
        xn = x.numpy()
        r = time_fn(lambda: sess.run(None, {name: xn}), L["warmup"], L["runs"])
        out[f"latency_{tag}_ms"], out[f"latency_{tag}_p90_ms"] = r["median_ms"], r["p90_ms"]
    return out


def save_state_dict_mb(model, path):
    """torch.save(state_dict) to `path`; returns the file size in MB (2^20 bytes)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return path.stat().st_size / 2**20


def file_mb(path):
    return Path(path).stat().st_size / 2**20
