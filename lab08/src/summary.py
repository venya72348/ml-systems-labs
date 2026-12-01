"""Lab 8, task 5: combined variant table, interleaved latency re-measurement, trade-off plots.

Single 10+50-run measurements of sub-millisecond models drift with CPU frequency / background load
(Lab 7 lesson). So the final latency of every variant is re-measured INTERLEAVED: R rounds, and in
each round every variant gets the same 10 warm-up + 50 timed runs in turn; we report the median of
the R per-round medians. Cached in results/latency_interleaved.csv (--force to redo).

    python lab08/src/summary.py
Outputs: results/variants_table.csv, results/latency_interleaved.csv, results/calibration_ablation.csv,
         results/tradeoff.png
"""
import argparse
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import (RES, VAR_DIR, calibration_set, load_cfg, load_data, load_fp32, ort_latency, read_json,
                    set_seed, setup_cpu, torch_latency)
from onnx_export import ONNX_DIR, session
from ptq import dynamic_quantize, static_quantize

ROUNDS = 5
TABLE = [  # (variant json, label, required by the task)
    ("fp32_baseline", "baseline (FP32)", True),
    ("fp32_pruned", "pruned (FP32)", True),
    ("fp32_distilled", "distilled (FP32)", True),
    ("dynamic_baseline", "dynamic quant", True),
    ("static_baseline", "static quant", True),
    ("static_pruned", "pruned + static quant", True),
    ("static_distilled", "distilled + static quant", True),
    ("dynamic_pruned", "pruned + dynamic quant", False),
    ("dynamic_distilled", "distilled + dynamic quant", False),
    ("ort_baseline", "baseline, ONNX Runtime", False),
    ("ort_pruned", "pruned, ONNX Runtime", False),
    ("ort_distilled", "distilled, ONNX Runtime", False),
    ("ort_int8_baseline", "baseline, ORT int8 (QDQ)", False),
]


def build_runners(cfg, data):
    calib, _ = calibration_set(cfg, data["train"][0])
    eng = cfg["quant"]["engine"]
    r = {}
    for base in ["baseline", "pruned", "distilled"]:
        fp = load_fp32(cfg, base)
        r[f"fp32_{base}"] = ("torch", fp)
        r[f"dynamic_{base}"] = ("torch", dynamic_quantize(fp))
        r[f"static_{base}"] = ("torch", static_quantize(fp, calib, eng))
        r[f"ort_{base}"] = ("ort", session(ONNX_DIR / f"{base}_fp32.onnx", cfg))
    r["ort_int8_baseline"] = ("ort", session(ONNX_DIR / "baseline_int8_qdq.onnx", cfg))
    return r


def interleaved(cfg, data):
    runners = build_runners(cfg, data)
    per = {k: {"b1": [], "bbig": []} for k in runners}
    for rnd in range(ROUNDS):
        for name, (kind, obj) in runners.items():
            m = torch_latency(obj, cfg) if kind == "torch" else ort_latency(obj, cfg)
            per[name]["b1"].append(m["latency_b1_ms"])
            per[name]["bbig"].append(m["latency_bbig_ms"])
        print(f"round {rnd + 1}/{ROUNDS} done", flush=True)
    rows = [{"variant": k, "latency_b1_ms": statistics.median(v["b1"]), "latency_bbig_ms": statistics.median(v["bbig"]),
             "b1_round_min": min(v["b1"]), "b1_round_max": max(v["b1"]),
             "bbig_round_min": min(v["bbig"]), "bbig_round_max": max(v["bbig"])} for k, v in per.items()]
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_cfg()
    set_seed(cfg["seed"])
    setup_cpu(cfg)
    lat_csv = RES / "latency_interleaved.csv"
    if args.force or not lat_csv.exists():
        interleaved(cfg, load_data(cfg)).to_csv(lat_csv, index=False)
    lat = pd.read_csv(lat_csv).set_index("variant")
    B = cfg["latency"]["big_batch"]
    rows = []
    for name, label, req in TABLE:
        v = read_json(VAR_DIR / f"{name}.json")
        rows.append({"variant": label, "key": name, "required": req, "accuracy": v["test_acc"],
                     "size_mb": v["size_mb"], "latency_b1_ms": lat.loc[name, "latency_b1_ms"],
                     f"latency_b{B}_ms": lat.loc[name, "latency_bbig_ms"], "backend": v["backend"],
                     "agreement_with_fp32": v.get("agreement_with_fp32")})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "variants_table.csv", index=False)
    print(df.to_string(index=False))

    abl = [read_json(p) for p in sorted(VAR_DIR.glob("static_baseline*.json"))]
    pd.DataFrame([{"calibration": a["calibration"], "test_acc": a["test_acc"], "test_loss": a["test_loss"],
                   "agreement_with_fp32": a["agreement_with_fp32"]} for a in abl]) \
        .sort_values("test_acc", ascending=False).to_csv(RES / "calibration_ablation.csv", index=False)
    plot(df, B)


def plot(df, B):
    colors = {"PyTorch FP32": "#4C72B0", "PyTorch int8 dynamic": "#DD8452", "PyTorch int8 static": "#C44E52",
              "ONNX Runtime CPU (FP32)": "#55A868", "ONNX Runtime CPU (int8": "#8172B3"}

    def color(b):
        return next(c for k, c in colors.items() if b.startswith(k))

    fig, ax = plt.subplots(1, 2, figsize=(15, 5.6))
    for a, xcol, xl in [(ax[0], "latency_b1_ms", "CPU latency, batch 1 (ms, median, log)"),
                        (ax[1], "size_mb", "size on disk (MB, log)")]:
        for _, r in df.iterrows():
            if xcol == "size_mb" and r["key"] in ("ort_baseline", "ort_pruned", "ort_distilled"):
                continue   # same weights, same size and accuracy as the FP32 PyTorch point
            a.scatter(r[xcol], 100 * r["accuracy"], s=70 if r["required"] else 40, color=color(r["backend"]),
                      marker="o" if r["required"] else "D", edgecolor="k", linewidth=0.5, zorder=3)
            a.annotate(r["variant"], (r[xcol], 100 * r["accuracy"]), fontsize=7, xytext=(5, 3),
                       textcoords="offset points")
        a.set_xscale("log")
        a.set_xlabel(xl)
        a.set_ylabel("test accuracy (%)")
        a.grid(alpha=0.3, which="both")
    for lab, c in zip(["PyTorch FP32", "PyTorch int8 dynamic (fbgemm)", "PyTorch int8 static FX (fbgemm)",
                       "ONNX Runtime FP32", "ONNX Runtime int8 QDQ"], colors.values()):
        ax[1].scatter([], [], color=c, label=lab)
    ax[1].legend(fontsize=8, loc="lower right")
    ax[0].set_title("Accuracy vs latency (circles = required variants, diamonds = extra)")
    ax[1].set_title("Accuracy vs size (ONNX FP32 files = same size as the FP32 .pt, not repeated)")
    fig.tight_layout()
    fig.savefig(RES / "tradeoff.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
