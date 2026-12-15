"""Lab 9: run every task in order, each as a separate process (no state shared between benchmarks).
Every script caches its result file, so a re-run only computes what is missing.

    python lab09/src/run_all.py            # about 10 min from scratch on the i7-8750H
    python lab09/src/run_all.py --force    # re-measure everything

Run it under the conditions of PROTOCOL.md (on AC power, other apps closed, nothing else running).
Right before every step the background CPU load (total, Windows Defender, top processes) is measured
and appended to results/hardware.json ("load_checks"); steps whose result file exists are skipped. Energy runs last because training heats the CPU.
"""
import subprocess
import sys
import time
from pathlib import Path

from common import RES, read_json, record_load, save_json

SRC = Path(__file__).resolve().parent
STEPS = {"latency.py": "latency.json", "batch_throughput.py": "batch_throughput.csv", "threads.py": "threads.csv",
         "roofline.py": "roofline.csv", "compare_ort.py": "compare_ort.json", "energy.py": "energy.json"}

if __name__ == "__main__":
    extra = ["--force"] if "--force" in sys.argv else []
    hw_path = RES / "hardware.json"
    if hw_path.exists() and extra:           # a full re-measure (--force) keeps only its own load checks
        hw = read_json(hw_path)
        hw["load_checks"] = []
        save_json(hw, hw_path)
    for s, out in STEPS.items():
        if (RES / out).exists() and not extra:  # cached: nothing is measured, so no load check is recorded
            print(f"=== {s}  (cached: {out} exists)", flush=True)
        else:
            chk = record_load(RES / "hardware.json", s)
            print(f"=== {s}  (load before: total {chk['total_cpu_percent']:.1f}%, "
                  f"MsMpEng {chk['msmpeng_cpu_percent']:.1f}%, AC {chk['ac_power']})", flush=True)
        t0 = time.perf_counter()
        r = subprocess.run([sys.executable, str(SRC / s)] + extra, cwd=SRC)
        print(f"=== {s}: exit {r.returncode}, {time.perf_counter() - t0:.1f} s", flush=True)
        if r.returncode:
            sys.exit(r.returncode)
