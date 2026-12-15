# Lab 9 benchmark protocol

Veniamin Vyrovyi, ID 72348. Written **before** any Lab 9 measurement was taken. It follows the benchmarking checklist of Reddi, *Machine Learning Systems*, Ch. 12.4: system under test, workload, metrics, run rules, reporting. The values are fixed in `configs/lab09.yaml`, and every script reads them from there.

## 1. System under test (SUT)

| | |
|---|---|
| Hardware | Laptop, Intel Core i7-8750H (Coffee Lake-H, 6 cores / 12 threads, 2.2 GHz base, up to 4.1 GHz turbo, AVX2 + FMA, 9 MB L3), 15.9 GB DDR4-2666 dual channel |
| Software | Windows 10 (19045), Python 3.11.8, PyTorch 2.3.1 (CPU execution, MKL / oneDNN), ONNX Runtime 1.18.0 (CPUExecutionProvider, all graph optimisations) |
| Model | The **Lab 7 / Lab 8 FP32 baseline CNN** `Net([32, 64, 128, 144])`, 997,434 parameters, 93.22% test accuracy (`lab07/models/baseline.pt`). Lab 8 recommends it, served through ONNX Runtime, for the Cloud/server target, which is also the Lab 10 deployment. |
| Device | **CPU only**. The GPU is not used for any latency or throughput number. |

`results/hardware.json` records the full software and hardware description automatically (`latency.py`).

## 2. Workload

- **Primary:** single-sample inference. One normalised 28×28 grayscale Fashion-MNIST test image (batch 1) per call, through the full model, output = 10 logits. The input is a real test image picked with seed 42 (`common.test_inputs`).
- **Secondary:** the same model at batch sizes 1…128 (task 3), at 1…12 threads (task 4), and in ONNX Runtime (task 7). Synthetic kernels (matmul, element-wise add) for the roofline (task 5).
- Data loading, preprocessing and Python start-up are **not** part of the timed region. Cold start (task 2) is measured separately in fresh processes.

## 3. Metrics

- **Latency**: wall-clock time of one call (`time.perf_counter`, ms), reported as **p50, p95, p99**, plus mean, std, min and max. Percentiles use `numpy.percentile` (linear interpolation).
- **Throughput**: images/s = batch / p50 latency of one call at that batch.
- **Speedup** (threads): p50(1 thread) / p50(n threads), against the ideal linear speedup n.
- **Roofline**: achieved GFLOP/s and GB/s, arithmetic intensity (FLOP/byte), against published peaks.
- **Energy and carbon**: kWh and kg CO₂eq from CodeCarbon 2.4.2 (offline, country POL).

## 4. Run rules

| Rule | Value |
|---|---|
| Warm-up | **10** untimed calls before every timed series |
| Repetitions | **100** individually timed calls per series (p99 of 100 samples is close to the 2nd-largest value, so one extra 1000-call run checks its stability) |
| Seed | **42** (input selection, weights of the training run, matmul operands) |
| Threads | **fixed at 6** (= physical cores): `torch.set_num_threads(6)`, ORT `intra_op_num_threads=6`, `inter_op_num_threads=1`. Task 4 varies this on purpose. |
| Gradients | off (`torch.inference_mode()`) |
| Order effects | PyTorch and ORT are measured **interleaved** in ≥ 5 rounds (10), with alternating order inside a round |
| Isolation | each task runs as a **separate process** (`run_all.py`), so no allocator or cache state carries over between tasks |
| Controlled conditions | laptop **plugged in (AC)**, other applications **closed**, **no background training** (the KWS project training is finished before Lab 9 starts), same Windows power plan for all runs, laptop on a hard surface. Every result file records AC state, power plan, CPU load in the second before the run, and current CPU frequency (`common.conditions`). |
| Exclusions | none. All timed calls are kept, outliers included. They are exactly what p95 and p99 are meant to show. |

## 5. Reporting

- Every number in `README.md` comes from a file in `results/` written by a script in `src/`. Raw per-call timings are in `results/raw/`.
- Latency is reported as percentiles, never as a single mean. Comparisons (task 7) report the mean ± std and the 95% confidence interval of the per-round p50, plus a Welch t-test. A difference is called real only if it is larger than the run-to-run variation.
- Known limits: single machine, laptop turbo boost and thermals (not disabled, because Windows offers no simple way to pin the frequency), and Windows timer and scheduler noise. These are stated with the results.

## 6. Amendment (2026-12-15, before the reported measurements)

The rule "other applications closed" could not be kept: Chrome had to stay open. A pre-check measured its background processes at 16–26% of the whole CPU, and later checks put it around 10–12%. Instead of waiting for an idle machine, the protocol was made robust to background load:

| Change | Value |
|---|---|
| Background-load record | right before every benchmark script: total CPU %, Windows Defender %, top 5 processes, AC state, all appended to `results/hardware.json` → `load_checks` (`run_all.py`) |
| Priority | every benchmark process, including the cold-start subprocesses, the uvicorn server and Locust in Lab 10, runs at **HIGH** priority (`psutil.HIGH_PRIORITY_CLASS`) |
| Repeats | every latency / throughput series (warm-up 10 + 100 calls, seed 42) runs **3 times**. The reported value is the **median across repeats**, with **min–max**, and that spread is the run-to-run variation |
| Threads | thread scaling uses **1, 2, 4, 6** (max = 6 physical cores). 12 logical threads are not measured, because SMT siblings plus background load would make them noise. 8 threads are measured and kept only if their 3 repeats agree within 20% |
| PyTorch vs ORT | unchanged: 10 interleaved rounds. The min–max of the per-round p50s is the run-to-run variation the difference must exceed |

Expected effect: background load mostly hits the **tail**. A call that loses its core to a Chrome thread for one scheduler quantum (~1–15 ms on Windows) becomes an outlier, so **p99 is inflated more than p50**, and the batch-1 percentiles (sub-millisecond to ~2 ms calls) are affected most. High priority makes such preemptions rarer but cannot remove them, so the p99 values are upper bounds for an idle machine.
