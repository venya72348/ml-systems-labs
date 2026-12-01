"""Lab 8: run every task in order, each as a separate process. Every script caches its results
(results/variants/*.json, latency_interleaved.csv), so a re-run only computes what is missing.

    python lab08/src/run_all.py            # about 3 min from scratch on the i7-8750H, seconds when cached
    python lab08/src/run_all.py --force    # recompute everything
"""
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
STEPS = ["manual_quant.py", "ptq.py", "onnx_export.py", "summary.py"]

if __name__ == "__main__":
    extra = ["--force"] if "--force" in sys.argv else []
    for s in STEPS:
        t0 = time.perf_counter()
        args = [sys.executable, str(SRC / s)] + extra
        print(f"=== {s}", flush=True)
        r = subprocess.run(args, cwd=SRC)
        print(f"=== {s}: exit {r.returncode}, {time.perf_counter() - t0:.1f} s", flush=True)
        if r.returncode:
            sys.exit(r.returncode)
