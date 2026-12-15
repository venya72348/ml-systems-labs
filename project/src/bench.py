"""KWS project: benchmark the trained DS-CNN with the Lab 9 protocol and check the proposal constraints.

Protocol (lab09/PROTOCOL.md incl. its amendment, with the proposal's deployment setting): CPU, HIGH priority,
**1 thread, batch 1**, a raw 1 s 16 kHz test clip in (log-mel feature extraction INCLUDED), warm-up 10,
100 individually timed calls, repeated 3 times, seed 42 -> p50 / p95 / p99 = median across the repeats. The front-end and the network are also timed separately (proposal risk:
"latency dominated by feature extraction"). The timing helpers and the run-conditions record are
imported from lab09/src/common.py, so this is literally the Lab 9 protocol.
Constraints (configs/kws.yaml): end-to-end p50 <= 50 ms and checkpoint size <= 5 MB.
Outputs: results/bench.json, results/bench_latency_hist.png

    python project/src/bench.py
"""
import importlib.util
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from kws_common import KWS, MODELS, PROJ, RES, load_cfg, n_params, path, save_json

CKPT = MODELS / "kws_dscnn_fp32.pt"
_spec = importlib.util.spec_from_file_location("lab09_common", PROJ.parent / "lab09" / "src" / "common.py")
lab09 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lab09)


def main():
    prio = lab09.high_priority()
    cfg = load_cfg()
    P = lab09.load_cfg()["protocol"]
    hw_path = RES / "hardware.json"                    # hardware + background load right before the benchmark
    hw = lab09.read_json(hw_path) if hw_path.exists() else {}
    hw.update(lab09.hardware_info())
    lab09.save_json(hw, hw_path)
    chk = lab09.record_load(hw_path, "bench.py")
    print(f"load before: total {chk['total_cpu_percent']:.1f}%, MsMpEng {chk['msmpeng_cpu_percent']:.1f}%")
    C = cfg["constraints"]
    threads = cfg["latency"]["threads"]
    torch.set_num_threads(threads)
    ck = torch.load(CKPT, map_location="cpu")
    model = KWS(cfg, ck["logmel_stats"]["mean"], ck["logmel_stats"]["std"])
    model.load_state_dict(ck["state_dict"])
    model.eval()

    xt = np.load(path(cfg, "processed_dir") / "test_x.npy", mmap_mode="r")
    i = int(np.random.default_rng(cfg["seed"]).integers(len(xt)))
    wav = torch.from_numpy(xt[i].astype(np.float32) / 32768.0)[None]          # one real test clip
    with torch.inference_mode():
        feats = model.frontend(wav)
    cond = lab09.conditions()
    res = {}
    for name, fn in (("end_to_end", lambda: model(wav)), ("frontend", lambda: model.frontend(wav)),
                     ("network", lambda: model.net(feats))):
        with torch.inference_mode():
            stats, pooled = lab09.repeat_series(fn, P["warmup"], P["reps"], P["repeats"])
        res[name] = {k: lab09.across(stats, k)["median"] for k in ("p50_ms", "p95_ms", "p99_ms", "mean_ms", "max_ms")}
        res[name]["p50_ms_min_max"] = [lab09.across(stats, "p50_ms")["min"], lab09.across(stats, "p50_ms")["max"]]
        res[name]["p99_ms_min_max"] = [lab09.across(stats, "p99_ms")["min"], lab09.across(stats, "p99_ms")["max"]]
        if name == "end_to_end":
            e2e = np.asarray(pooled)
    size_mb = CKPT.stat().st_size / 2**20
    out = {
        "protocol": {"threads": threads, "batch": 1, "warmup": P["warmup"], "reps": P["reps"],
                     "repeats": P["repeats"], "priority": prio, "seed": cfg["seed"],
                     "statistic": "median across repeats of each per-repeat percentile",
                     "input": f"test clip #{i} (raw 16 kHz waveform, log-mel included)"},
        "latency": res,
        "frontend_share_of_p50": res["frontend"]["p50_ms"] / res["end_to_end"]["p50_ms"],
        "params": n_params(model),
        "size_mb_checkpoint": size_mb,
        "constraints": {"latency_ms_max": C["latency_ms_max"], "size_mb_max": C["size_mb_max"],
                        "latency_p50_ok": res["end_to_end"]["p50_ms"] <= C["latency_ms_max"],
                        "latency_p99_ok": res["end_to_end"]["p99_ms"] <= C["latency_ms_max"],
                        "size_ok": size_mb <= C["size_mb_max"]},
        "conditions": cond, "conditions_at_end": lab09.conditions(),
    }
    save_json(out, RES / "bench.json")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(e2e, bins=40, color="#2c6fbb", label=f"{len(e2e)} calls (3 repeats pooled)")
    for k, ls in (("p50_ms", "-"), ("p95_ms", "--"), ("p99_ms", ":")):
        ax.axvline(res["end_to_end"][k], color="k", ls=ls, label=f"{k[:3]} {res['end_to_end'][k]:.2f} ms")
    ax.set_xlabel("end-to-end latency per 1 s clip (ms), log-mel + DS-CNN, 1 thread, batch 1")
    ax.set_ylabel("calls")
    ax.set_title(f"KWS latency (constraint {C['latency_ms_max']} ms is far right of this axis)"
                 if res["end_to_end"]["max_ms"] < C["latency_ms_max"] / 2 else "KWS latency")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RES / "bench_latency_hist.png", dpi=130)
    plt.close(fig)
    print(json.dumps({k: v for k, v in out.items() if k not in ("conditions", "conditions_at_end")}, indent=1))


if __name__ == "__main__":
    main()
