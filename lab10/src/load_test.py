"""Lab 10, task 4: start the service with uvicorn, run headless Locust at each concurrency, build the table.

  1. writes `payload_images` normalised test images (seed 42) to results/locust_payloads.json
  2. starts `uvicorn app:app` (1 worker, port from the config); requests go to a separate log
     (logs/loadtest_requests.jsonl) so load-test traffic does not pollute the monitoring log
  3. one discarded warm-up run (1 user), then `locust --headless -u N -r N -t <duration>` for N in [1, 10, 50, 100]
  4. results/locust/u<N>_stats.csv (Locust's own CSV) -> results/load_test.csv with p50 / p95 / p99 / RPS,
     plus the server-side time from the request log, and the Lab 9 offline numbers for comparison
Run it with nothing else using the CPU (PROTOCOL.md of Lab 9).

    python lab10/src/load_test.py [--force]
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from preprocessing import LAB_DIR, Schema, load_cfg

SRC = LAB_DIR / "src"
RES = LAB_DIR / "results"
LOC = RES / "locust"
OUT = RES / "load_test.csv"
SERVER_LOG = LAB_DIR / "logs" / "loadtest_requests.jsonl"
LAB09 = LAB_DIR.parent / "lab09" / "results"

_spec = importlib.util.spec_from_file_location("lab09_common", LAB_DIR.parent / "lab09" / "src" / "common.py")
lab09 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lab09)          # high_priority(): same helper as the Lab 9 benchmarks


def payloads(cfg):
    from torchvision import datasets
    te = datasets.FashionMNIST((LAB_DIR / cfg["data"]["root"]).resolve(), train=False, download=True)
    rng = np.random.default_rng(cfg["seed"])
    idx = rng.choice(len(te), cfg["load_test"]["payload_images"], replace=False)
    sch = Schema(cfg)
    imgs = [np.round(sch.normalize_raw(te.data[i].numpy()), 6).tolist() for i in idx]
    p = RES / "locust_payloads.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(imgs), encoding="utf-8")
    return p


def wait_health(url, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url + "/health", timeout=2) as r:
                if r.status == 200:
                    return json.loads(r.read())
        except OSError:
            time.sleep(0.5)
    raise RuntimeError("service did not become healthy")


def run_locust(url, users, seconds, prefix, env):
    """Headless Locust at HIGH priority. All users start within ~1 s (-r = users) and --reset-stats drops the
    ramp-up, so the statistics cover about `seconds` of steady load (-t adds 2 s for the ramp)."""
    cmd = [sys.executable, "-m", "locust", "-f", str(SRC / "locustfile.py"), "--headless", "-u", str(users),
           "-r", str(users), "-t", f"{seconds + 2}s", "--reset-stats", "--host", url, "--only-summary",
           "--csv", str(prefix), "--loglevel", "WARNING"]
    p = subprocess.Popen(cmd, env=env, cwd=SRC)
    lab09.high_priority(p.pid)
    if p.wait():
        raise RuntimeError(f"locust exited with {p.returncode}")


def server_times(n_before):
    """latency_ms logged by the service (validation + ORT + softmax) for the requests of one run."""
    lines = SERVER_LOG.read_text(encoding="utf-8").splitlines()[n_before:]
    return np.array([json.loads(l)["latency_ms"] for l in lines])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if OUT.exists() and not args.force:
        print(f"{OUT.name} exists (use --force)")
        return
    cfg = load_cfg()
    L = cfg["load_test"]
    url = f"http://{L['host']}:{L['port']}"
    pay = payloads(cfg)
    LOC.mkdir(parents=True, exist_ok=True)
    SERVER_LOG.parent.mkdir(parents=True, exist_ok=True)
    SERVER_LOG.write_text("", encoding="utf-8")
    env = dict(os.environ, LAB10_LOG=str(SERVER_LOG), LAB10_PAYLOADS=str(pay))
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "app:app", "--host", L["host"], "--port",
                               str(L["port"]), "--workers", "1", "--log-level", "warning"], cwd=SRC, env=env)
    server_priority = lab09.high_priority(server.pid)
    lab09.high_priority()
    rows = []
    try:
        health = wait_health(url)
        run_locust(url, 1, L["warmup_s"], LOC / "warmup", env)
        for u in L["users"]:
            n0 = len(SERVER_LOG.read_text(encoding="utf-8").splitlines())
            run_locust(url, u, L["duration_s"], LOC / f"u{u}", env)
            st = pd.read_csv(LOC / f"u{u}_stats.csv")
            agg = st[st["Name"] == "Aggregated"].iloc[0]
            srv = server_times(n0)
            rows.append({"users": u, "requests": int(agg["Request Count"]), "failures": int(agg["Failure Count"]),
                         "rps": float(agg["Requests/s"]), "p50_ms": float(agg["50%"]), "p95_ms": float(agg["95%"]),
                         "p99_ms": float(agg["99%"]), "mean_ms": float(agg["Average Response Time"]),
                         "max_ms": float(agg["Max Response Time"]),
                         "server_p50_ms": float(np.percentile(srv, 50)), "server_p99_ms": float(np.percentile(srv, 99))})
            print(rows[-1], flush=True)
    finally:
        server.terminate()
        server.wait(timeout=30)
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)

    # Lab 9 offline numbers (same model, same 6 threads, batch 1, no HTTP)
    off = {}
    cmp_path = LAB09 / "compare_ort.json"
    if cmp_path.exists():
        c = json.loads(cmp_path.read_text(encoding="utf-8"))
        off = {be: c[be]["pooled"] for be in ("pytorch", "onnxruntime")}
    summary = {"service": health, "server_priority": server_priority, "locust_priority": "high", "reset_stats_after_ramp": True, "offline_lab09_pooled_b1": off, "duration_s": L["duration_s"],
               "workers": 1, "ort_threads": cfg["model"]["ort_threads"]}
    (RES / "load_test.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for k, m in (("p50_ms", "o-"), ("p95_ms", "s--"), ("p99_ms", "^:")):
        ax[0].plot(df["users"], df[k], m, label=f"HTTP {k[:3]}")
    if off:
        ax[0].axhline(off["onnxruntime"]["p50_ms"], color="#d9822b", lw=1, label="Lab 9 offline ORT p50")
        ax[0].axhline(off["pytorch"]["p50_ms"], color="#2c6fbb", lw=1, label="Lab 9 offline PyTorch p50")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("concurrent users (closed loop, no think time)")
    ax[0].set_ylabel("latency (ms, log)")
    ax[0].set_title("Client-side latency through HTTP vs offline")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3, which="both")
    ax[1].plot(df["users"], df["rps"], "o-")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("concurrent users")
    ax[1].set_ylabel("requests / s")
    ax[1].set_title("Throughput (1 uvicorn worker)")
    ax[1].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(RES / "load_test.png", dpi=130)
    plt.close(fig)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
