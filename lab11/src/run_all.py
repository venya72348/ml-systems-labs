"""Lab 11: run every task in order, each as a separate process. Every script caches its result file
(results/*.csv / *.json, models/*.pt), so a re-run only computes what is missing.

    python lab11/src/run_all.py            # about 3 min from scratch (GTX 1050 Ti for the fine-tuning), seconds when cached
    python lab11/src/run_all.py --force    # retrain and recompute everything
"""
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
STEPS = [["corruptions.py", "--model", "baseline"],      # task 1
         ["fgsm.py"],                                     # task 2: trains clean_ft / adv_ft, FGSM sweep
         ["corruptions.py", "--model", "clean_ft"],       # task 2: corruptions on the fine-tuned models
         ["corruptions.py", "--model", "adv_ft"],
         ["fairness.py"]]                                 # task 3

if __name__ == "__main__":
    extra = ["--force"] if "--force" in sys.argv else []
    for s in STEPS:
        t0 = time.perf_counter()
        print(f"=== {' '.join(s)}", flush=True)
        r = subprocess.run([sys.executable, str(SRC / s[0])] + s[1:] + extra, cwd=SRC)
        print(f"=== {' '.join(s)}: exit {r.returncode}, {time.perf_counter() - t0:.1f} s", flush=True)
        if r.returncode:
            sys.exit(r.returncode)
