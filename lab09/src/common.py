"""Lab 9 shared code: config, run conditions, model / ONNX loading, the timing protocol and percentiles.

Data loading, the model family (`Net`) and the hardware description are reused from Lab 8
(which reuses Lab 7), so the model and inputs are exactly the ones benchmarked there.
Every latency in Lab 9 goes through `time_calls` + `percentiles`, so PyTorch and ONNX Runtime
are measured with the same protocol (PROTOCOL.md). Not meant to be run directly.
"""
import importlib.util
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import psutil
import torch
import yaml

LAB_DIR = Path(__file__).resolve().parents[1]
ROOT = LAB_DIR.parent
RES = LAB_DIR / "results"
RAW = RES / "raw"                  # every individual timing (one value in ms per line)
CPU = torch.device("cpu")

# ---- reuse Lab 8 (and through it Lab 7): data loader, Net, JSON helpers, hardware info
_spec = importlib.util.spec_from_file_location("lab08_common", ROOT / "lab08" / "src" / "common.py")
lab08 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lab08)
Net = lab08.Net
n_params = lab08.n_params
save_json = lab08.save_json
read_json = lab08.read_json


def load_cfg():
    with open(LAB_DIR / "configs" / "lab09.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def setup_cpu(threads):
    """Fixed intra-op thread count (run rule). Inter-op parallelism is not used by this model."""
    torch.set_num_threads(threads)


# ---------------------------------------------------------------- run conditions
def _power_plan():
    try:
        raw = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, timeout=10).stdout
        out = raw.decode("oem", errors="replace").strip()   # console code page (cp866 on a Russian/Ukrainian Windows)
        guid = out.split(":")[-1].strip().split()[0] if ":" in out else ""
        known = {"381b4222-f694-41f0-9685-ff5bb260df2e": "Balanced",
                 "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c": "High performance",
                 "a1841308-3541-4fab-bc81-f71556f20b4a": "Power saver"}
        return f"{known.get(guid, out)} ({guid})" if guid else out
    except Exception as e:          # not Windows / powercfg missing
        return f"unknown ({e.__class__.__name__})"


def conditions():
    """Controlled-conditions check recorded next to every result (PROTOCOL.md, run rules)."""
    bat = psutil.sensors_battery()
    load = psutil.cpu_percent(interval=1.0)
    freq = psutil.cpu_freq()
    return {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ac_power": None if bat is None else bool(bat.power_plugged),
        "battery_percent": None if bat is None else bat.percent,
        "power_plan": _power_plan(),
        "cpu_load_percent_1s_before": load,
        "cpu_freq_mhz_current": None if freq is None else freq.current,
        "cpu_freq_mhz_max": None if freq is None else freq.max,
        "ram_used_percent": psutil.virtual_memory().percent,
        "torch_threads": torch.get_num_threads(),
    }


def load_check(seconds=3.0, quiet_below=5.0):
    """Background CPU load right before a benchmark: total %, Windows Defender (MsMpEng.exe) % and the
    top 5 processes (% of the whole CPU, i.e. per-process % / logical cores)."""
    n = psutil.cpu_count()
    procs = list(psutil.process_iter(["name"]))
    for p in procs:
        try:
            p.cpu_percent(None)
        except psutil.Error:
            pass
    total = psutil.cpu_percent(interval=seconds)
    rows = []
    for p in procs:
        try:
            rows.append((p.cpu_percent(None) / n, p.info["name"] or "?"))
        except psutil.Error:
            pass
    rows = [r for r in rows if r[1] != "System Idle Process"]
    defender = sum(c for c, name in rows if name.lower() == "msmpeng.exe")
    bat = psutil.sensors_battery()
    return {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "window_s": seconds, "total_cpu_percent": total,
            "msmpeng_cpu_percent": round(defender, 1),
            "top_processes": [{"name": name, "cpu_percent": round(c, 1)} for c, name in sorted(rows, reverse=True)[:5]],
            "ac_power": None if bat is None else bool(bat.power_plugged),
            "quiet": total < quiet_below}


def record_load(hw_path, step):
    """Append a load_check() for `step` to the `load_checks` list of a hardware.json (created if missing)."""
    hw_path = Path(hw_path)
    hw = read_json(hw_path) if hw_path.exists() else {}
    rec = {"step": step, **load_check()}
    hw.setdefault("load_checks", []).append(rec)
    save_json(hw, hw_path)
    return rec


def hardware_info():
    info = lab08.hardware_info()
    for k in ("quantized_engine", "supported_engines"):
        info.pop(k, None)
    info.update(numpy=np.__version__, machine=platform.machine(),
                mkl_available=torch.backends.mkl.is_available(),
                mkldnn_available=torch.backends.mkldnn.is_available(),
                torch_parallel_info=[s.strip() for s in torch.__config__.parallel_info().splitlines()[:8]])
    return info


# ---------------------------------------------------------------- data / model
def load_data(cfg):
    """Fashion-MNIST, Lab 7 loader and normalisation (mean 0.2860, std 0.3530), CPU tensors."""
    return lab08.lab07.load_data({"data": cfg["data"]}, device=CPU)


def test_inputs(x_test, batch, seed=42):
    """`batch` real test images chosen with a fixed seed (the content does not change the cost of a
    dense CNN, but real images keep the inputs realistic)."""
    idx = torch.randperm(len(x_test), generator=torch.Generator().manual_seed(seed))[:batch]
    return x_test[idx].contiguous()


def load_model(cfg):
    ck = torch.load((LAB_DIR / cfg["model"]["checkpoint"]).resolve(), map_location=CPU)
    m = Net(ck["widths"])
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def export_onnx(cfg, model=None):
    """FP32 ONNX of the baseline with a dynamic batch axis (same export as Lab 8, task 4)."""
    path = LAB_DIR / cfg["model"]["onnx"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        model = model or load_model(cfg)
        torch.onnx.export(model, torch.randn(1, 1, 28, 28), str(path), opset_version=cfg["model"]["opset"],
                          input_names=["input"], output_names=["logits"],
                          dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    return path


def ort_session(path, threads):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def torch_fn(model, x):
    def f():
        with torch.inference_mode():
            return model(x)
    return f


def ort_fn(sess, x):
    name, xn = sess.get_inputs()[0].name, x.numpy()
    return lambda: sess.run(None, {name: xn})


# ---------------------------------------------------------------- timing protocol
def time_calls(fn, warmup, reps):
    """`warmup` untimed calls, then `reps` individually timed calls (perf_counter); list of ms."""
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return ts


def high_priority(pid=None):
    """Raise a process (default: this one) to HIGH priority so background apps disturb it less
    (protocol amendment, PROTOCOL.md section 6). Windows: HIGH_PRIORITY_CLASS; elsewhere: nice -10 if allowed."""
    p = psutil.Process(pid)
    try:
        p.nice(psutil.HIGH_PRIORITY_CLASS if hasattr(psutil, "HIGH_PRIORITY_CLASS") else -10)
    except (psutil.AccessDenied, PermissionError):
        return "unchanged (access denied)"
    return str(p.nice())


def repeat_series(fn, warmup, reps, repeats):
    """The protocol series (warm-up + reps timed calls) run `repeats` times back to back.
    Returns (per-repeat percentile dicts, all timings pooled)."""
    stats, pooled = [], []
    for _ in range(repeats):
        ts = time_calls(fn, warmup, reps)
        stats.append(percentiles(ts))
        pooled += ts
    return stats, pooled


def across(stats, key):
    """Median across repeats of one statistic, with min and max (the run-to-run spread)."""
    v = np.array([s[key] for s in stats], dtype=float)
    return {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max()),
            "spread_rel": float((v.max() - v.min()) / np.median(v)), "values": v.tolist()}


def percentiles(ts):
    a = np.asarray(ts, dtype=float)
    return {"n": int(a.size), "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
            "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(a.mean()), "std_ms": float(a.std(ddof=1)),
            "min_ms": float(a.min()), "max_ms": float(a.max())}


def save_raw(name, ts):
    RAW.mkdir(parents=True, exist_ok=True)
    np.savetxt(RAW / name, np.asarray(ts, dtype=float), fmt="%.6f")


def load_raw(name):
    return np.loadtxt(RAW / name)
