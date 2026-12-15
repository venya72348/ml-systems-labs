"""Lab 9, task 4: CPU thread scaling, PyTorch FP32, thread counts [1, 2, 4, 6] (max = 6 physical cores).

Every (batch, thread count) point runs in its OWN fresh process (`--point b n`, HIGH priority): changing
torch.set_num_threads repeatedly inside one process resizes the OpenMP pool mid-run and gave inconsistent
numbers (a first attempt measured 64 ms at b=64 / 6 threads vs 42 ms in batch_throughput.py). In each
process: torch.set_num_threads(n) once, then the protocol (warm-up 10 + 100 timed calls)
repeated 3 times, at batch 1 (the serving case) and batch 64 (enough work per call to parallelise).
p50 = median across the 3 repeats (min-max kept). Speedup = p50(1 thread) / p50(n threads), against
ideal linear speedup = n. Amendment (PROTOCOL.md s.6): 12 logical threads are not measured (SMT siblings
+ background load = noise); 8 threads is measured and kept only if its 3 repeats agree within
`clean_spread_max` (20%) at every batch, otherwise it is reported as dropped.
Outputs: results/threads.csv, results/threads.json, results/threads.png

    python lab09/src/threads.py [--force]
"""
import argparse
import json
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import psutil
import torch

from common import (RES, across, conditions, high_priority, load_cfg, load_data, load_model, repeat_series, save_json,
                    set_seed, test_inputs, torch_fn)

OUT = RES / "threads.csv"


def point(batch, threads):
    """One (batch, threads) point in a fresh process: 3 x (warm-up + 100 calls); prints the per-repeat stats."""
    high_priority()
    torch.set_num_threads(threads)
    cfg = load_cfg()
    P = cfg["protocol"]
    set_seed(cfg["seed"])
    model = load_model(cfg)
    x = test_inputs(load_data(cfg)["test"][0], batch, cfg["seed"])
    stats, _ = repeat_series(torch_fn(model, x), P["warmup"], P["reps"], P["repeats"])
    print(json.dumps(stats))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--point", nargs=2, type=int, metavar=("BATCH", "THREADS"), help="internal: measure one point")
    args = ap.parse_args()
    if args.point:
        return point(*args.point)
    if OUT.exists() and not args.force:
        print(f"{OUT.name} exists (use --force)")
        return
    prio = high_priority()
    cfg = load_cfg()
    P, T = cfg["protocol"], cfg["threads"]
    cond = conditions()
    rows = []
    for b in T["batches"]:
        for n in T["counts"] + T["optional_counts"]:
            proc = subprocess.Popen([sys.executable, __file__, "--point", str(b), str(n)], stdout=subprocess.PIPE,
                                    text=True, cwd=RES.parent / "src")
            high_priority(proc.pid)
            out, _ = proc.communicate()
            if proc.returncode:
                raise RuntimeError(f"point b={b} n={n} failed")
            stats = json.loads(out.strip().splitlines()[-1])
            a = across(stats, "p50_ms")
            rows.append({"batch": b, "threads": n, "p50_ms": a["median"], "p50_ms_min": a["min"],
                         "p50_ms_max": a["max"], "spread_rel": a["spread_rel"],
                         "p99_ms": across(stats, "p99_ms")["median"], "optional": n in T["optional_counts"]})
            print(f"b={b:3d} threads={n:2d} p50 {a['median']:.3f} ms ({a['min']:.3f}-{a['max']:.3f})", flush=True)
    df = pd.DataFrame(rows)
    kept_optional, dropped = [], []
    for n in T["optional_counts"]:
        clean = bool((df[df.threads == n]["spread_rel"] <= T["clean_spread_max"]).all())
        (kept_optional if clean else dropped).append(n)
    df["kept"] = ~df["optional"] | df["threads"].isin(kept_optional)
    one = df[df.threads == 1].set_index("batch")["p50_ms"]
    df["speedup"] = df.apply(lambda r: one[r["batch"]] / r["p50_ms"], axis=1)
    df["ideal_speedup"] = df["threads"]
    df["efficiency"] = df["speedup"] / df["threads"]
    df.to_csv(OUT, index=False)
    save_json({"conditions": cond, "conditions_at_end": conditions(), "process_priority": prio,
               "physical_cores": psutil.cpu_count(logical=False), "logical_cores": psutil.cpu_count(),
               "optional_kept": kept_optional, "optional_dropped": dropped,
               "clean_spread_max": T["clean_spread_max"], "not_measured": [12],
               "isolation": "one fresh process per (batch, threads) point"}, RES / "threads.json")

    k = df[df.kept]
    fig, ax = plt.subplots(figsize=(7, 5))
    mx = int(k["threads"].max())
    ax.plot([1, mx], [1, mx], "k--", lw=1, label="ideal linear")
    for b, c in zip(T["batches"], ("#2c6fbb", "#d9822b")):
        g = k[k.batch == b]
        lo = one[b] / g["p50_ms_max"]
        hi = one[b] / g["p50_ms_min"]
        ax.errorbar(g["threads"], g["speedup"], yerr=[g["speedup"] - lo, hi - g["speedup"]], fmt="o-", color=c,
                    capsize=3, label=f"batch {b} (median of 3, bars = min-max)")
        for _, r in g.iterrows():
            ax.annotate(f"{r['p50_ms']:.2f} ms", (r["threads"], r["speedup"]), textcoords="offset points",
                        xytext=(4, -10), fontsize=7, color=c)
    ax.axvline(psutil.cpu_count(logical=False), color="grey", ls=":", lw=1, label="physical cores (6)")
    ax.set_xlabel("torch intra-op threads")
    ax.set_ylabel("speedup = p50(1 thread) / p50(n threads)")
    ax.set_title("Thread scaling, PyTorch FP32 (labels: p50 latency)")
    ax.set_xticks(sorted(k["threads"].unique()))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "threads.png", dpi=130)
    plt.close(fig)
    print(df[["batch", "threads", "p50_ms", "spread_rel", "speedup", "efficiency", "kept"]].to_string(index=False))
    print("optional kept:", kept_optional, "dropped:", dropped)


if __name__ == "__main__":
    main()
