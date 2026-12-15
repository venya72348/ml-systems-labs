"""Lab 10: run every step in order, each as a separate process.

    python lab10/src/run_all.py            # about 4 min (export, tests, 4 x 30 s load test, drift demo)
    python lab10/src/run_all.py --force    # redo the export and the load test

Steps: export_model.py (artifact + model card), pytest (output saved to results/pytest_output.txt),
load_test.py (uvicorn + Locust), drift.py --simulate (drift demo through the API).
Right before every step the background CPU load is measured with the Lab 9 helper and appended to
results/hardware.json ("load_checks"); cached steps get none. Run the load test with nothing else using the CPU.
"""
import importlib.util
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
LAB = SRC.parent
HW = LAB / "results" / "hardware.json"
force = ["--force"] if "--force" in sys.argv else []
STEPS = [
    ("export_model.py", [sys.executable, str(SRC / "export_model.py")] + force),
    ("pytest", [sys.executable, "-m", "pytest", str(LAB / "tests"), "-v", "-s", "-p", "no:cacheprovider"]),
    ("load_test.py", [sys.executable, str(SRC / "load_test.py")] + force),
    ("drift.py --simulate", [sys.executable, str(SRC / "drift.py"), "--simulate"]),
]

CACHE = {"export_model.py": LAB / "models" / "model_card.json", "load_test.py": LAB / "results" / "load_test.csv"}


def lab09_common():
    spec = importlib.util.spec_from_file_location("lab09_common", LAB.parent / "lab09" / "src" / "common.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if __name__ == "__main__":
    lab09 = lab09_common()
    HW.parent.mkdir(exist_ok=True)
    hw = lab09.read_json(HW) if HW.exists() else {}
    hw.update({k: v for k, v in lab09.hardware_info().items() if k != "torch_threads"})
    lab09.save_json(hw, HW)
    for name, cmd in STEPS:
        cached = CACHE.get(name)
        if cached and cached.exists() and not force:  # nothing is measured, so no load check is recorded
            print(f"=== {name}  (cached: {cached.name} exists)", flush=True)
        else:
            chk = lab09.record_load(HW, name)
            print(f"=== {name}  (load before: total {chk['total_cpu_percent']:.1f}%, "
                  f"MsMpEng {chk['msmpeng_cpu_percent']:.1f}%, AC {chk['ac_power']})", flush=True)
        t0 = time.perf_counter()
        if name == "pytest":
            r = subprocess.run(cmd, cwd=LAB.parent, capture_output=True, text=True)
            (LAB / "results" / "pytest_output.txt").write_text(r.stdout + r.stderr, encoding="utf-8")
            print(r.stdout.splitlines()[-1] if r.stdout else r.stderr, flush=True)
        else:
            r = subprocess.run(cmd, cwd=SRC)
        print(f"=== {name}: exit {r.returncode}, {time.perf_counter() - t0:.1f} s", flush=True)
        if r.returncode:
            sys.exit(r.returncode)
