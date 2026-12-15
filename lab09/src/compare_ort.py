"""Lab 9, task 7: PyTorch FP32 vs ONNX Runtime FP32 under the same protocol, with honest statistics.

Batch 1, 6 threads (PyTorch intra-op = ORT intra_op_num_threads = 6). `rounds` (10) interleaved rounds;
inside a round each backend gets the full protocol (warm-up 10 + 100 timed calls), and the order of
the two backends alternates between rounds so neither always runs first. One round gives one p50 per
backend; the round-to-round spread of those p50s is the run-to-run variation.
Reported: mean +- std and the 95% t-interval of the per-round p50s, Welch's t-test on them, and
whether the 95% intervals overlap. Also the pooled p50 / p95 / p99 over all rounds (used by Lab 10).
Outputs: results/compare_ort.json, results/compare_rounds.csv, results/compare_ort.png

    python lab09/src/compare_ort.py [--force]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats

from common import (RES, conditions, export_onnx, high_priority, load_cfg, load_data, load_model, ort_fn, ort_session,
                    percentiles, save_json, save_raw, set_seed, setup_cpu, test_inputs, time_calls, torch_fn)

OUT = RES / "compare_ort.json"


def ci95(v):
    v = np.asarray(v, dtype=float)
    m, s = v.mean(), v.std(ddof=1)
    h = stats.t.ppf(0.975, len(v) - 1) * s / np.sqrt(len(v))
    return {"median_ms": float(np.median(v)), "mean_ms": float(m), "std_ms": float(s), "ci95_low_ms": float(m - h), "ci95_high_ms": float(m + h),
            "cv_percent": float(100 * s / m), "min_ms": float(v.min()), "max_ms": float(v.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if OUT.exists() and not args.force:
        print(f"{OUT.name} exists (use --force)")
        return
    prio = high_priority()
    cfg = load_cfg()
    P, C = cfg["protocol"], cfg["compare"]
    set_seed(cfg["seed"])
    setup_cpu(P["threads"])
    model = load_model(cfg)
    sess = ort_session(export_onnx(cfg, model), P["threads"])
    xte = load_data(cfg)["test"][0]
    x = test_inputs(xte, 1, cfg["seed"])

    # same numbers out of both backends (sanity check, 256 test images)
    xb = test_inputs(xte, 256, cfg["seed"])
    with torch.inference_mode():
        lt = model(xb).numpy()
    lo = sess.run(None, {sess.get_inputs()[0].name: xb.numpy()})[0]
    max_diff = float(np.abs(lt - lo).max())

    cond = conditions()
    fns = {"pytorch": torch_fn(model, x), "onnxruntime": ort_fn(sess, x)}
    rows, pooled = [], {k: [] for k in fns}
    for r in range(C["rounds"]):
        order = list(fns) if r % 2 == 0 else list(fns)[::-1]
        for be in order:
            ts = time_calls(fns[be], P["warmup"], P["reps"])
            pooled[be] += ts
            rows.append({"round": r + 1, "backend": be, "position_in_round": order.index(be) + 1, **percentiles(ts)})
            print(f"round {r + 1:2d} {be:12s} p50 {rows[-1]['p50_ms']:.4f} ms", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "compare_rounds.csv", index=False)
    for be, ts in pooled.items():
        save_raw(f"compare_{be}_b1_pooled.txt", ts)

    p50 = {be: df[df.backend == be]["p50_ms"].to_numpy() for be in fns}
    summ = {be: {"round_p50": ci95(p50[be]), "pooled": percentiles(pooled[be])} for be in fns}
    t = stats.ttest_ind(p50["pytorch"], p50["onnxruntime"], equal_var=False)
    a, b = summ["pytorch"]["round_p50"], summ["onnxruntime"]["round_p50"]
    overlap = not (a["ci95_low_ms"] > b["ci95_high_ms"] or b["ci95_low_ms"] > a["ci95_high_ms"])
    diff = a["mean_ms"] - b["mean_ms"]
    res = {
        "process_priority": prio,
        "protocol": {"batch": 1, "threads": P["threads"], "warmup": P["warmup"], "reps": P["reps"],
                     "rounds": C["rounds"], "order": "alternating per round"},
        "max_abs_logit_diff_256_images": max_diff,
        **summ,
        "difference_ms": diff,
        "speedup_pytorch_over_ort": a["mean_ms"] / b["mean_ms"],
        "welch_t": float(t.statistic), "welch_p": float(t.pvalue), "alpha": C["alpha"],
        "ci95_overlap": overlap,
        "max_run_to_run_range_ms": float(max(a["max_ms"] - a["min_ms"], b["max_ms"] - b["min_ms"])),
        "difference_exceeds_run_to_run_variation": bool(t.pvalue < C["alpha"] and not overlap
                                                        and abs(diff) > max(a["max_ms"] - a["min_ms"],
                                                                            b["max_ms"] - b["min_ms"])),
        "conditions": cond, "conditions_at_end": conditions(),
    }
    save_json(res, OUT)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, (be, c) in enumerate((("pytorch", "#2c6fbb"), ("onnxruntime", "#d9822b"))):
        v = p50[be]
        ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, color=c, s=25, zorder=3,
                   label=f"{be}: per-round p50")
        s = summ[be]["round_p50"]
        ax.errorbar(i + 0.3, s["mean_ms"], yerr=[[s["mean_ms"] - s["ci95_low_ms"]], [s["ci95_high_ms"] - s["mean_ms"]]],
                    fmt="o", color="k", capsize=5)
        ax.annotate(f"mean {s['mean_ms']:.3f} ms\n95% CI [{s['ci95_low_ms']:.3f}, {s['ci95_high_ms']:.3f}]",
                    (i + 0.33, s["mean_ms"]), fontsize=8, xytext=(6, 0), textcoords="offset points")
    ax.set_xticks([0, 1], ["PyTorch FP32", "ONNX Runtime FP32"])
    ax.set_xlim(-0.5, 2.0)
    ax.set_yscale("log")
    ax.set_ylabel("p50 latency per round (ms, log), batch 1, 6 threads")
    ax.set_title(f"{C['rounds']} interleaved rounds; Welch p = {t.pvalue:.1e}")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(RES / "compare_ort.png", dpi=130)
    plt.close(fig)
    print({k: v for k, v in res.items() if k not in ("conditions", "conditions_at_end")})


if __name__ == "__main__":
    main()
