"""Lab 9, task 2 helper: one cold start, measured inside a FRESH Python process.

Launched by latency.py (`cold_processes` times per backend), never imported. It times, from
process start: the imports, loading the model (PyTorch checkpoint or ONNX Runtime session) and
then the first `cold_calls` single-image inferences one by one, with NO warm-up. It prints one
JSON line on stdout that latency.py collects.

    python lab09/src/cold_start.py --backend torch|ort
"""
import time

T_START = time.perf_counter()

import argparse  # noqa: E402
import json  # noqa: E402

import torch  # noqa: E402

T_TORCH = time.perf_counter()

from common import export_onnx, high_priority, load_cfg, load_model, ort_session, setup_cpu  # noqa: E402

T_IMPORT = time.perf_counter()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["torch", "ort"], required=True)
    args = ap.parse_args()
    high_priority()                 # also set by the parent right after spawn
    cfg = load_cfg()
    P = cfg["protocol"]
    setup_cpu(P["threads"])
    x = torch.randn(1, 1, 28, 28, generator=torch.Generator().manual_seed(cfg["seed"]))
    t0 = time.perf_counter()
    if args.backend == "torch":
        model = load_model(cfg)

        def fn():
            with torch.inference_mode():
                model(x)
    else:
        sess = ort_session(export_onnx(cfg), P["threads"])
        name, xn = sess.get_inputs()[0].name, x.numpy()

        def fn():
            sess.run(None, {name: xn})
    t_load = (time.perf_counter() - t0) * 1000
    calls = []
    for _ in range(P["cold_calls"]):
        t = time.perf_counter()
        fn()
        calls.append((time.perf_counter() - t) * 1000)
    print(json.dumps({"backend": args.backend, "import_torch_ms": (T_TORCH - T_START) * 1000,
                      "import_rest_ms": (T_IMPORT - T_TORCH) * 1000, "load_ms": t_load, "calls_ms": calls}))


if __name__ == "__main__":
    main()
