"""Lab 9, task 5: roofline-style experiment on the i7-8750H (6 threads, FP32).

  - matmul  C = A @ B, n in [128 .. 2048]:   FLOP/s = 2 n^3 / t,  intensity = 2n^3 / (3 * 4 n^2) FLOP/byte
  - element-wise add c = a + b (out= preallocated), N elements: bandwidth = 3 * 4 * N / t, intensity = 1/12
    N runs from 0.75 MB to 384 MB of traffic, i.e. from L2-resident to far above the 9 MB L3
  - the Fashion-MNIST CNN itself at batch 1 and batch 128: FLOPs = 2 x MACs of every conv / linear layer
    (forward hooks), bytes = weights + every conv / linear input and output activation, counted once
Peaks are the published numbers in the config (see README for sources). Each workload is classified by
comparing its arithmetic intensity with the ridge point = peak FLOP/s / peak bandwidth.
Outputs: results/roofline.csv, results/roofline.json, results/roofline.png

    python lab09/src/roofline.py [--force]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from common import (RES, across, conditions, high_priority, load_cfg, load_data, load_model, repeat_series, save_json,
                    set_seed, setup_cpu, test_inputs, torch_fn)

OUT = RES / "roofline.csv"


def peaks(R):
    base = R["cores"] * R["base_ghz"] * 1e9 * R["flops_per_cycle_fp32"]
    turbo = R["cores"] * R["turbo_all_core_ghz"] * 1e9 * R["flops_per_cycle_fp32"]
    bw = R["mem_bw_gbs"] * 1e9
    return {"peak_flops_base": base, "peak_flops_turbo": turbo, "peak_bw": bw,
            "ridge_base": base / bw, "ridge_turbo": turbo / bw}


def cnn_cost(model, batch):
    """FLOPs (2 x MACs) and bytes (weights + layer I/O, FP32) of conv / linear layers for one call."""
    flops, act_bytes = 0, 0
    hooks = []

    def hook(m, inp, out):
        nonlocal flops, act_bytes
        x = inp[0]
        if isinstance(m, nn.Conv2d):
            k = m.in_channels // m.groups * m.kernel_size[0] * m.kernel_size[1]
            flops += 2 * out.numel() * k
        else:
            flops += 2 * out.numel() * m.in_features
        act_bytes += 4 * (x.numel() + out.numel())

    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            hooks.append(m.register_forward_hook(hook))
    with torch.inference_mode():
        model(torch.zeros(batch, 1, 28, 28))
    for h in hooks:
        h.remove()
    w_bytes = sum(p.numel() * 4 for p in model.parameters())
    return flops, w_bytes, act_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if OUT.exists() and not args.force:
        print(f"{OUT.name} exists (use --force)")
        return
    prio = high_priority()
    cfg = load_cfg()
    P, R = cfg["protocol"], cfg["roofline"]
    nrep = P["repeats"]

    def p50(fn, warmup, reps):
        """median across `repeats` of the per-repeat p50 (+ spread)"""
        a = across(repeat_series(fn, warmup, reps, nrep)[0], "p50_ms")
        return a["median"], a["spread_rel"]

    set_seed(cfg["seed"])
    setup_cpu(P["threads"])
    pk = peaks(R)
    cond = conditions()
    rows = []
    g = torch.Generator().manual_seed(cfg["seed"])
    for n in R["matmul_sizes"]:
        a, b = torch.randn(n, n, generator=g), torch.randn(n, n, generator=g)
        c = torch.empty(n, n)
        t, sp = p50(lambda: torch.mm(a, b, out=c), 3, R["matmul_reps"])
        fl, by = 2 * n ** 3, 3 * 4 * n * n
        rows.append({"workload": f"matmul n={n}", "kind": "matmul", "size": n, "p50_ms": t, "spread_rel": sp,
                     "flops": fl, "bytes": by, "gflop_s": fl / t / 1e6, "gb_s": by / t / 1e6,
                     "working_set_mb": by / 2**20})
        print(rows[-1], flush=True)
    for N in R["add_sizes"]:
        a, b = torch.randn(N, generator=g), torch.randn(N, generator=g)
        c = torch.empty(N)
        t, sp = p50(lambda: torch.add(a, b, out=c), 3, R["add_reps"])
        by = 3 * 4 * N
        rows.append({"workload": f"add N={N}", "kind": "add", "size": N, "p50_ms": t, "spread_rel": sp,
                     "flops": N, "bytes": by, "gflop_s": N / t / 1e6, "gb_s": by / t / 1e6,
                     "working_set_mb": by / 2**20})
        print(rows[-1], flush=True)
    model = load_model(cfg)
    xte = load_data(cfg)["test"][0]
    for bsz in (1, 128):
        fl, wb, ab = cnn_cost(model, bsz)
        t, sp = p50(torch_fn(model, test_inputs(xte, bsz, cfg["seed"])), P["warmup"], P["reps"])
        rows.append({"workload": f"CNN batch {bsz}", "kind": "cnn", "size": bsz, "p50_ms": t, "spread_rel": sp,
                     "flops": fl, "bytes": wb + ab, "gflop_s": fl / t / 1e6,
                     "gb_s": (wb + ab) / t / 1e6, "working_set_mb": (wb + ab) / 2**20,
                     "weight_bytes": wb, "activation_bytes": ab})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df["intensity_flop_per_byte"] = df["flops"] / df["bytes"]
    df["bound_by_roofline"] = np.where(df["intensity_flop_per_byte"] >= pk["ridge_base"], "compute", "memory")
    df["attainable_gflop_s"] = np.minimum(pk["peak_flops_base"], df["intensity_flop_per_byte"] * pk["peak_bw"]) / 1e9
    df["fraction_of_attainable"] = df["gflop_s"] / df["attainable_gflop_s"]
    df["fraction_of_peak_bw"] = df["gb_s"] * 1e9 / pk["peak_bw"]
    df["above_l3"] = df["working_set_mb"] > R["l3_mb"]
    df.to_csv(OUT, index=False)
    save_json({"peaks": pk, "published": R, "repeats": nrep, "process_priority": prio, "conditions": cond, "conditions_at_end": conditions(),
               "best_matmul_gflop_s": float(df[df.kind == "matmul"]["gflop_s"].max()),
               "best_add_gb_s": float(df[df.kind == "add"]["gb_s"].max()),
               "add_gb_s_largest": float(df[df.kind == "add"].iloc[-1]["gb_s"])}, RES / "roofline.json")

    fig, ax = plt.subplots(figsize=(9, 6))
    I = np.logspace(-2, 3, 400)
    for peak, ls, lab in ((pk["peak_flops_base"], "-", "base 2.2 GHz"), (pk["peak_flops_turbo"], "--", "all-core turbo 3.9 GHz")):
        ax.plot(I, np.minimum(peak, I * pk["peak_bw"]) / 1e9, "k", ls=ls, lw=1.3,
                label=f"roof: {peak / 1e9:.0f} GFLOP/s ({lab}), {pk['peak_bw'] / 1e9:.1f} GB/s")
    styles = {"matmul": ("o", "#2c6fbb"), "add": ("s", "#d9822b"), "cnn": ("D", "#3a9a5b")}
    for _, r in df.iterrows():
        mk, c = styles[r["kind"]]
        ax.scatter(r["intensity_flop_per_byte"], r["gflop_s"], marker=mk, color=c, s=45, zorder=3)
        ax.annotate(r["workload"].replace("matmul ", "").replace("add ", ""), (r["intensity_flop_per_byte"], r["gflop_s"]),
                    textcoords="offset points", xytext=(5, -3), fontsize=7, color=c)
    for k, (mk, c) in styles.items():
        ax.scatter([], [], marker=mk, color=c, label={"matmul": "matmul (torch.mm)", "add": "element-wise add",
                                                      "cnn": "Fashion-MNIST CNN (PyTorch)"}[k])
    ax.axvline(pk["ridge_base"], color="grey", ls=":", lw=1)
    ax.text(pk["ridge_base"] * 1.05, 0.02, f"ridge {pk['ridge_base']:.1f} FLOP/B", color="grey", fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOP / byte)")
    ax.set_ylabel("achieved GFLOP/s")
    ax.set_title("Roofline, i7-8750H, FP32, 6 threads (published peaks, measured points)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_ylim(0.01, 2000)
    fig.tight_layout()
    fig.savefig(RES / "roofline.png", dpi=130)
    plt.close(fig)
    print(df[["workload", "p50_ms", "gflop_s", "gb_s", "intensity_flop_per_byte", "bound_by_roofline"]].to_string())


if __name__ == "__main__":
    main()
