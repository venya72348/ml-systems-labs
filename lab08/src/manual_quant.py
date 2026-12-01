"""Lab 8, task 1: manual symmetric quantization of single weight tensors of the FP32 baseline.

For each tensor (fc1 = 90% of all weights, conv3 = the largest conv) and b in {8, 4, 2}:
    qmax  = 2^(b-1) - 1                       (127, 7, 1)
    scale = max|W| / qmax                     per tensor, or per output channel (dim 0)
    q     = round(clamp(W / scale, -qmax, qmax))      zero-point = 0
    W_hat = q * scale
and report MSE(W, W_hat), SQNR, the share of weights that collapse to 0, and the test accuracy
of the baseline when only that one tensor is replaced by W_hat (all else FP32).

    python lab08/src/manual_quant.py      (skipped if results/manual_quant.csv exists; --force to redo)
Outputs: results/manual_quant.csv, results/manual_quant.png
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from common import RES, evaluate, load_cfg, load_data, load_fp32, set_seed, setup_cpu


def quantize_symmetric(w, bits, per_channel):
    qmax = 2 ** (bits - 1) - 1
    if per_channel:
        amax = w.abs().reshape(w.shape[0], -1).amax(dim=1)
        scale = (amax / qmax).clamp_min(1e-12).reshape(-1, *([1] * (w.dim() - 1)))
    else:
        scale = (w.abs().max() / qmax).clamp_min(1e-12)
    q = torch.round(torch.clamp(w / scale, -qmax, qmax))
    return q * scale, q, scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    if (RES / "manual_quant.csv").exists() and not ap.parse_args().force:
        print("cached: results/manual_quant.csv (--force to redo)")
        plot(pd.read_csv(RES / "manual_quant.csv"))
        return
    cfg = load_cfg()
    set_seed(cfg["seed"])
    setup_cpu(cfg)
    data = load_data(cfg)
    base = load_fp32(cfg, "baseline")
    base_acc, _ = evaluate(base, *data["test"])
    rows = []
    for layer in cfg["manual_quant"]["layers"]:
        w = getattr(base, layer).weight.detach().clone()
        power = float((w ** 2).mean())
        for bits in cfg["manual_quant"]["bits"]:
            for per_channel in (False, True):
                w_hat, q, scale = quantize_symmetric(w, bits, per_channel)
                mse = float(((w - w_hat) ** 2).mean())
                m = load_fp32(cfg, "baseline")
                with torch.no_grad():
                    getattr(m, layer).weight.copy_(w_hat)
                acc, _ = evaluate(m, *data["test"])
                rows.append({
                    "layer": layer, "shape": "x".join(map(str, w.shape)), "numel": w.numel(),
                    "bits": bits, "qmax": 2 ** (bits - 1) - 1,
                    "granularity": "per-channel" if per_channel else "per-tensor",
                    "scale_mean": float(scale.mean()), "mse": mse,
                    "sqnr_db": 10 * np.log10(power / mse), "zero_frac": float((q == 0).float().mean()),
                    "test_acc_layer_quantized": acc, "test_acc_fp32": base_acc,
                })
                print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "manual_quant.csv", index=False)
    plot(df)


def plot(df):
    layers = list(df["layer"].unique())
    fig, ax = plt.subplots(1, len(layers), figsize=(5.2 * len(layers), 3.8))
    ax = np.atleast_1d(ax)
    for a, layer in zip(ax, layers):
        d = df[df["layer"] == layer]
        bits = sorted(d["bits"].unique(), reverse=True)
        xs = np.arange(len(bits))
        for k, (g, c) in enumerate([("per-tensor", "#4C72B0"), ("per-channel", "#DD8452")]):
            vals = [d[(d["bits"] == b) & (d["granularity"] == g)]["mse"].iloc[0] for b in bits]
            bars = a.bar(xs + (k - 0.5) * 0.38, vals, 0.38, label=g, color=c)
            for bar, b in zip(bars, bits):
                acc = d[(d["bits"] == b) & (d["granularity"] == g)]["test_acc_layer_quantized"].iloc[0]
                a.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.15, f"{100 * acc:.1f}%",
                       ha="center", fontsize=7)
        a.set_yscale("log")
        a.set_xticks(xs, [f"int{b}" for b in bits])
        a.set_ylabel("weight MSE (log)")
        a.set_title(f"{layer} {d['shape'].iloc[0]}\n(labels: test acc with only this tensor quantized)", fontsize=9)
        a.grid(alpha=0.3, axis="y")
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "manual_quant.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
