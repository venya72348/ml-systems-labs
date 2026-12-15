"""Lab 9, task 3: throughput vs batch size [1, 2, 4, ..., 128], PyTorch FP32 and ONNX Runtime FP32.

Every batch size uses the protocol (6 threads, warm-up 10, 100 timed calls). Throughput =
batch / p50 latency. "Stops improving" = the first batch b at which doubling to 2b adds less than
`saturation_gain` (10%) throughput.
Outputs: results/batch_throughput.csv, results/batch_throughput.json, results/batch_throughput.png

    python lab09/src/batch_throughput.py [--force]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import (RES, across, conditions, export_onnx, high_priority, load_cfg, load_data, load_model, ort_fn,
                    ort_session, repeat_series, save_json, set_seed, setup_cpu, test_inputs, torch_fn)

OUT = RES / "batch_throughput.csv"


def saturation(df, gain):
    """First batch whose doubling adds < gain throughput (None if it still grows at the largest batch)."""
    thr = df.set_index("batch")["throughput_img_s"]
    bs = list(thr.index)
    for a, b in zip(bs, bs[1:]):
        if thr[b] / thr[a] - 1 < gain:
            return int(a)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if OUT.exists() and not args.force:
        print(f"{OUT.name} exists (use --force)")
        return
    prio = high_priority()
    cfg = load_cfg()
    P = cfg["protocol"]
    set_seed(cfg["seed"])
    setup_cpu(P["threads"])
    model = load_model(cfg)
    sess = ort_session(export_onnx(cfg, model), P["threads"])
    xte = load_data(cfg)["test"][0]
    cond = conditions()
    rows = []
    for b in cfg["batch"]["sizes"]:
        x = test_inputs(xte, b, cfg["seed"])
        for backend, fn in (("pytorch", torch_fn(model, x)), ("onnxruntime", ort_fn(sess, x))):
            stats, _ = repeat_series(fn, P["warmup"], P["reps"], P["repeats"])
            a50, a99 = across(stats, "p50_ms"), across(stats, "p99_ms")
            rows.append({"backend": backend, "batch": b, "p50_ms": a50["median"], "p50_ms_min": a50["min"],
                         "p50_ms_max": a50["max"], "p99_ms": a99["median"],
                         "throughput_img_s": b / a50["median"] * 1000,
                         "throughput_min_img_s": b / a50["max"] * 1000, "throughput_max_img_s": b / a50["min"] * 1000,
                         "per_image_ms": a50["median"] / b, "repeats": P["repeats"]})
            print(f"{backend:12s} b={b:4d} p50 {a50['median']:8.3f} ms ({a50['min']:.3f}-{a50['max']:.3f})  "
                  f"{rows[-1]['throughput_img_s']:9.0f} img/s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    gain = cfg["batch"]["saturation_gain"]
    summary = {"saturation_gain": gain, "repeats": P["repeats"], "process_priority": prio, "conditions": cond,
               "conditions_at_end": conditions()}
    for be, g in df.groupby("backend"):
        g = g.sort_values("batch")
        summary[be] = {"saturation_batch": saturation(g, gain),
                       "max_throughput_img_s": float(g["throughput_img_s"].max()),
                       "max_throughput_batch": int(g.loc[g["throughput_img_s"].idxmax(), "batch"]),
                       "throughput_b1_img_s": float(g.iloc[0]["throughput_img_s"])}
    save_json(summary, RES / "batch_throughput.json")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for be, c in (("pytorch", "#2c6fbb"), ("onnxruntime", "#d9822b")):
        g = df[df.backend == be].sort_values("batch")
        ax[0].plot(g["batch"], g["throughput_img_s"], "o-", color=c, label=f"{be} (median of 3 repeats)")
        ax[0].fill_between(g["batch"], g["throughput_min_img_s"], g["throughput_max_img_s"], color=c, alpha=0.2)
        s = summary[be]["saturation_batch"]
        if s:
            y = g.set_index("batch").loc[s, "throughput_img_s"]
            ax[0].annotate(f"saturates at b={s}", (s, y), textcoords="offset points", xytext=(-10, 12),
                           color=c, fontsize=8, arrowprops=dict(arrowstyle="->", color=c))
        ax[1].plot(g["batch"], g["per_image_ms"], "o-", color=c, label=be)
    for a in ax:
        a.set_xscale("log", base=2)
        a.set_xlabel("batch size")
        a.grid(alpha=0.3, which="both")
        a.legend()
    ax[0].set_ylabel("throughput (images / s) = batch / p50")
    ax[0].set_title("Throughput vs batch size (6 threads)")
    ax[1].set_yscale("log")
    ax[1].set_ylabel("p50 latency per image (ms, log)")
    ax[1].set_title("Amortised time per image")
    fig.tight_layout()
    fig.savefig(RES / "batch_throughput.png", dpi=130)
    plt.close(fig)
    print(summary)


if __name__ == "__main__":
    main()
