"""Lab 9, task 1 (environment record) and task 2: single-sample latency and cold start.

  - results/hardware.json: system under test + run conditions (the background-load checks are added by run_all.py)
  - steady state: PyTorch FP32, batch 1, protocol warm-up 10 + 100 timed calls, repeated 3 times ->
    p50 / p95 / p99 per repeat; reported as the median across repeats with min-max
  - the same for ONNX Runtime (used as the steady-state reference of its cold start)
  - cold start: `cold_processes` fresh processes per backend (cold_start.py), first calls with no warm-up
Outputs: results/latency.json, results/raw/latency_*.txt, results/latency_hist.png, results/cold_start.png

    python lab09/src/latency.py [--force]
"""
import argparse
import json
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import (LAB_DIR, RES, across, conditions, export_onnx, hardware_info, high_priority, load_cfg,
                    load_data, load_model, ort_fn, ort_session, percentiles, read_json, repeat_series, save_json,
                    save_raw, set_seed, setup_cpu, test_inputs, torch_fn)

OUT = RES / "latency.json"


def cold_runs(cfg, backend):
    runs = []
    for _ in range(cfg["protocol"]["cold_processes"]):
        p = subprocess.Popen([sys.executable, str(LAB_DIR / "src" / "cold_start.py"), "--backend", backend],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=LAB_DIR / "src")
        high_priority(p.pid)                      # as early as possible (the import phase is part of cold start)
        out, err = p.communicate()
        if p.returncode:
            raise RuntimeError(err)
        runs.append(json.loads(out.strip().splitlines()[-1]))
    return runs


def plot_hist(ts_by_rep, st, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    pooled = np.concatenate(ts_by_rep)
    hi = np.percentile(pooled, 99.5)
    bins = np.linspace(pooled.min(), hi, 60)
    ax.hist([t[t <= hi] for t in ts_by_rep], bins=bins, stacked=True,
            label=[f"repeat {i + 1} (n={len(t)})" for i, t in enumerate(ts_by_rep)])
    for k, ls in (("p50_ms", "-"), ("p95_ms", "--"), ("p99_ms", ":")):
        a = st[k]
        ax.axvline(a["median"], color="k", ls=ls, lw=1.2,
                   label=f"{k[:3]} = {a['median']:.2f} ms (median of repeats; {a['min']:.2f}-{a['max']:.2f})")
    ax.set_xlabel("latency per call (ms), batch 1, PyTorch FP32, 6 threads")
    ax.set_ylabel("calls")
    ax.set_title("Single-sample latency, 3 x 100 calls (values above the pooled 99.5th percentile not drawn)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_cold(cold, steady, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, be in zip(axes, ("torch", "ort")):
        for i, r in enumerate(cold[be]):
            ax.plot(range(1, len(r["calls_ms"]) + 1), r["calls_ms"], "o-", ms=3, lw=1, alpha=0.8,
                    label=f"process {i + 1}")
        ax.axhline(steady[be], color="k", ls="--", lw=1, label=f"steady-state p50 {steady[be]:.2f} ms")
        ax.set_yscale("log")
        ax.set_xlabel("call number in a fresh process (no warm-up)")
        ax.set_title({"torch": "PyTorch FP32", "ort": "ONNX Runtime FP32"}[be])
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("latency (ms, log scale)")
    fig.suptitle("Cold start: the first calls of a new process, batch 1, 6 threads")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def summarize(stats):
    return {k: across(stats, k) for k in ("p50_ms", "p95_ms", "p99_ms", "mean_ms", "max_ms")}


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
    hw_path = RES / "hardware.json"
    old = read_json(hw_path) if hw_path.exists() else {}
    hw = hardware_info()
    hw["conditions_at_start"] = conditions()
    hw["process_priority"] = prio
    hw["load_checks"] = old.get("load_checks", [])          # written by run_all.py before every step
    save_json(hw, hw_path)

    model = load_model(cfg)
    export_onnx(cfg, model)                         # so the ORT cold start does not include the export
    x = test_inputs(load_data(cfg)["test"][0], 1, cfg["seed"])
    sess = ort_session(export_onnx(cfg), P["threads"])
    res = {"protocol": {k: P[k] for k in ("threads", "warmup", "reps", "repeats", "cold_calls", "cold_processes")},
           "process_priority": prio}
    ts_by_rep = {}
    for be, fn in (("torch", torch_fn(model, x)), ("ort", ort_fn(sess, x))):
        stats, pooled = repeat_series(fn, P["warmup"], P["reps"], P["repeats"])
        reps = [np.asarray(pooled[i * P["reps"]:(i + 1) * P["reps"]]) for i in range(P["repeats"])]
        ts_by_rep[be] = reps
        save_raw(f"latency_{be}_b1.txt", pooled)
        res[f"{be}_b1"] = {"per_repeat": stats, "across_repeats": summarize(stats), "pooled": percentiles(pooled)}

    cold = {be: cold_runs(cfg, be) for be in ("torch", "ort")}
    steady = {be: res[f"{be}_b1"]["across_repeats"]["p50_ms"]["median"] for be in ("torch", "ort")}
    cold_summary = {}
    for be, runs in cold.items():
        calls = np.array([r["calls_ms"] for r in runs])
        cold_summary[be] = {
            "first_call_ms_median": float(np.median(calls[:, 0])),
            "first_call_ms_min": float(calls[:, 0].min()), "first_call_ms_max": float(calls[:, 0].max()),
            "second_call_ms_median": float(np.median(calls[:, 1])),
            "calls_3_to_10_ms_median": float(np.median(calls[:, 2:10])),
            "last_10_calls_ms_median": float(np.median(calls[:, -10:])),
            "first_call_over_steady_p50": float(np.median(calls[:, 0]) / steady[be]),
            "import_torch_ms_median": float(np.median([r["import_torch_ms"] for r in runs])),
            "import_rest_ms_median": float(np.median([r["import_rest_ms"] for r in runs])),
            "load_ms_median": float(np.median([r["load_ms"] for r in runs])),
            "steady_p50_ms": steady[be],
        }
    res.update(cold_start=cold_summary, cold_raw=cold, conditions_at_end=conditions())
    save_json(res, OUT)
    plot_hist(ts_by_rep["torch"], res["torch_b1"]["across_repeats"], RES / "latency_hist.png")
    plot_cold(cold, steady, RES / "cold_start.png")
    print(json.dumps({"torch": res["torch_b1"]["across_repeats"], "ort": res["ort_b1"]["across_repeats"],
                      "cold": cold_summary}, indent=1))


if __name__ == "__main__":
    main()
