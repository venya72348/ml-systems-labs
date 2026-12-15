# Lab 9: Benchmarking and acceleration concepts

Veniamin Vyrovyi, ID 72348. Reading: Reddi, *Machine Learning Systems*, Ch. 11 §11.3–11.4, Ch. 12 §§12.4–12.9, Ch. 18 §18.3.4.

**Model:** the Lab 7 FP32 baseline CNN `Net([32, 64, 128, 144])` (997,434 parameters, 93.22% test accuracy, `lab07/models/baseline.pt`). Lab 8 recommends this model, served by ONNX Runtime, for the **Cloud/server** target, which is the target Lab 10 deploys. Every measurement is on the **CPU**.

The benchmark protocol was written **before** any measurement: [`PROTOCOL.md`](PROTOCOL.md), following the Reddi Ch. 12.4 checklist. Every number below comes from a file in `results/` written by the scripts in `src/`.

## Hardware and backend

| | |
|---|---|
| CPU | Intel Core i7-8750H (Coffee Lake-H), 6 cores / 12 threads, AVX2 + FMA, 9 MB L3 |
| RAM | 15.9 GB DDR4-2666, dual channel |
| Software | Windows 10 (19045), Python 3.11.8, PyTorch 2.3.1 (MKL / oneDNN CPU kernels), ONNX Runtime 1.18.0 (CPUExecutionProvider, all graph optimisations) |
| Threads | 6 intra-op threads (= physical cores) for PyTorch and ORT, 1 inter-op thread (task 4 varies this) |
| Power | on AC power for every script, Windows "Balanced" power plan (GUID `381b4222-…`), process priority **HIGH** (`results/hardware.json`) |

`results/hardware.json` holds the full environment record, plus one **background-load check** taken right before every script (`load_checks`: total CPU %, Windows Defender %, top 5 processes, AC state). `psutil` reports the clock as 2208 MHz both "current" and "max". On Windows it returns the nominal base clock, so turbo cannot be observed from Python.

### Protocol deviation

Chrome had to stay open during the measurements, and other desktop apps were running. The load checks show **1.3–32% total background CPU** before the individual scripts. The largest consumers were Chrome (up to 21% of the whole CPU before `latency.py`), Telegram (12% before `roofline.py`) and the IDE (11% before the thread re-run). Mitigation, fixed in [`PROTOCOL.md` §6](PROTOCOL.md) before the reported runs:

- every benchmark process, including the cold-start subprocesses, runs at **HIGH priority**;
- the thread study stops at **6 physical cores**, plus 8 only if it runs cleanly. The 12 logical threads were dropped, because SMT plus background load makes them noise;
- every latency or throughput series (warm-up 10, 100 timed calls, seed 42) is **repeated 3 times**. The reported value is the **median across repeats**, with the **min–max**.

**Expected effect:** background threads mostly add **tail** latency. A call that loses its core for one Windows scheduler quantum becomes an outlier, so **p99 is inflated more than p50**, and the short batch-1 calls are hit hardest. The data shows this. The PyTorch batch-1 p50 was **1.92 ms** in `compare_ort.py` (3.8% background load), **2.22 ms** in `batch_throughput.py` (21%), **2.65 ms** in `latency.py` (31.5%), and **3.45 ms** for the CNN point in `roofline.py` (32%). The p99 values below should therefore be read as **upper bounds** for an idle machine.

## Files and how to reproduce

| Path | What |
|---|---|
| `PROTOCOL.md` | task 1: the benchmark protocol (SUT, workload, metrics, run rules, reporting) and its amendment |
| `configs/lab09.yaml` | protocol values (threads, warm-up, reps, repeats, seed), batch sizes, thread counts, published peaks, energy settings |
| `src/common.py` | **shared helpers**: Lab 8 / Lab 7 data loader and `Net`, ONNX export and ORT session, `time_calls` / `repeat_series` / `percentiles`, run conditions, background-load check, HIGH priority |
| `src/latency.py`, `src/cold_start.py` | task 2 (and the hardware record) |
| `src/batch_throughput.py` | task 3 |
| `src/threads.py` | task 4 (one fresh process per point) |
| `src/roofline.py` | task 5 |
| `src/energy.py` | task 6 (CodeCarbon via the Lab 7 `energy_meter`) |
| `src/compare_ort.py` | task 7 |
| `src/run_all.py` | runs all six, each as a separate process, with a load check before each |
| `results/raw/` | every individual timing (ms, one per line) |
| `results/onnx/` | ONNX export of the model (git-ignored, regenerated) |

```bash
.venv\Scripts\activate
python lab09/src/run_all.py           # about 12 min; a re-run skips every task whose result file exists
python lab09/src/run_all.py --force   # re-measure everything
```

---

## Task 1: protocol

See [`PROTOCOL.md`](PROTOCOL.md). Summary:

| SUT | workload | metrics | run rules | reporting |
|---|---|---|---|---|
| i7-8750H laptop on AC power, PyTorch 2.3.1 / ORT 1.18.0, FP32 baseline CNN | single-sample inference (one normalised 28×28 test image, batch 1); secondary: batch 1–128, threads 1–8, roofline kernels | p50 / p95 / p99 latency (`perf_counter` per call), throughput = batch / p50 | warm-up 10, 100 timed calls, seed 42, 6 threads fixed, `inference_mode`, each task in its own process, ORT and PyTorch interleaved; amendment: HIGH priority, 3 repeats, load check | raw timings kept, percentiles not means, 95% CI and Welch test for comparisons, limits stated |

## Task 2: single-sample latency and cold start

PyTorch FP32, batch 1, 6 threads. Each value is the **median across 3 repeats** of (warm-up 10 + 100 calls), with min–max in brackets (`results/latency.json`):

| backend | p50 | p95 | p99 |
|---|---|---|---|
| **PyTorch FP32** | **2.65 ms** (2.43–2.79) | 5.17 ms (4.29–5.40) | 7.35 ms (6.62–8.10) |
| ONNX Runtime FP32 (reference) | 0.340 ms (0.338–0.428) | 0.465 ms (0.436–0.866) | 0.609 ms (0.454–1.208) |

![latency histogram](results/latency_hist.png)

- The distribution is **right-skewed**. p99 is 2.8× the p50 for PyTorch, and p99 varies by about ±10% between repeats. A p99 estimated from 100 samples rests on about 1 sample, which is why the protocol repeats the series.
- This script ran with **31.5% background load**, the worst of the session. The quieter `compare_ort.py` run gives a PyTorch p50 of 1.93 ms and p99 of 2.78 ms over 1000 pooled calls (task 7). The p50 is 27% lower there, but the **p99 drops to 38%** of the value above. The tail is where the background load shows up.

**Cold start.** Five fresh processes per backend, timing the first 30 calls with no warm-up (`results/cold_start.png`, `latency.json` → `cold_start`):

| | PyTorch | ONNX Runtime |
|---|---|---|
| `import torch` | 3,754 ms | 3,652 ms (the probe imports torch too) |
| load model / create session | 22 ms | 111 ms (graph optimisation, weight pre-packing) |
| **1st inference** | **9.80 ms** (7.70–12.60) = **3.7×** steady p50 | **0.80 ms** (0.61–1.34) = **2.4×** steady p50 |
| 2nd inference | 2.92 ms | 0.342 ms |
| calls 3–10 | 2.47 ms | 0.338 ms |

![cold start](results/cold_start.png)

- **The first call is the cold one.** PyTorch's first forward pass allocates its buffers, initialises the oneDNN primitives and starts the OpenMP thread pool. From the 2nd or 3rd call on, latency is at steady state, so the protocol's 10 warm-up calls are more than enough.
- ORT moves that work into **session creation**: 111 ms against 22 ms for loading a state_dict. Its first `run()` is then only 2.4× slower than steady state.
- For a server the real cold start is the **process**: about 3.8 s of Python imports. This is why Lab 10 loads the model **once at startup** (FastAPI lifespan) and why `/health` should report ready only after loading.

## Task 3: throughput vs batch size

Throughput = batch / p50, where p50 is the median of 3 repeats; the shaded bands in the plot show min–max (`results/batch_throughput.csv`):

| batch | PyTorch p50 (ms) | **PyTorch img/s** | ORT p50 (ms) | **ORT img/s** |
|---|---|---|---|---|
| 1 | 2.22 | 451 | 0.334 | 2,990 |
| 2 | 2.86 | 700 | 0.535 | 3,741 |
| 4 | 3.59 | 1,116 | 0.986 | 4,058 |
| 8 | 5.72 | 1,399 | 1.22 | 6,561 |
| 16 | 10.59 | 1,511 | 2.40 | **6,655** |
| 32 | 20.52 | **1,559** | 5.21 | 6,145 |
| 64 | 42.10 | 1,520 | 10.79 | 5,933 |
| 128 | 84.67 | 1,512 | 22.91 | 5,586 |

![throughput](results/batch_throughput.png)

**Where it stops improving.** The rule in the config says throughput stops improving at the first batch whose doubling adds **less than 10%**.
- **PyTorch saturates at batch 8.** Going to 16 adds 8%, the peak of 1,559 img/s comes at batch 32, and beyond that throughput is flat to slightly lower. At batch 1 most of the 2.2 ms is fixed per-call overhead (Python, dispatcher, thread wake-up). Batching spreads that overhead over more images until real compute dominates, at 0.66 ms per image from batch 16 to 128.
- **ONNX Runtime** formally triggers the rule at batch 2, because batch 4 was a noisy point: its fastest repeat (0.632 ms) would give 6,329 img/s. Read from the curve, ORT **saturates at batch 8–16**, with a peak of 6,655 img/s, and then *drops* by 16% up to batch 128. With larger batches the conv activations (about 0.58 MB per image, task 5) stop fitting in the 9 MB L3, so the kernels start streaming from DRAM.
- ORT is **4.3× faster than PyTorch at its peak** and 6.6× faster at batch 1. Its fixed overhead per call is much smaller, which is the same finding as Lab 8.

## Task 4: thread scaling

`torch.set_num_threads(n)`, with **one fresh process per (batch, threads) point**. Each point is the median of 3 repeats (`results/threads.csv`):

| threads | b=1 p50 (ms) | b=1 speedup | b=64 p50 (ms) | **b=64 speedup** | ideal |
|---|---|---|---|---|---|
| 1 | 3.12 (2.45–3.69) | 1.00 | 89.4 | 1.00 | 1 |
| 2 | 3.35 | 0.93 | 56.1 | 1.59 | 2 |
| 4 | 2.94 | 1.06 | 52.4 | 1.70 | 4 |
| 6 (physical cores) | 2.49 | 1.25 | 47.6 | 1.88 | 6 |
| 8 (optional, kept) | 2.34 | 1.33 | **38.0** | **2.35** | 8 |

![thread scaling](results/threads.png)

- **Batch 1 does not scale.** The best speedup is 1.33×. A single image costs about 60 MFLOP (task 5), which splits into chunks too small to pay for waking and synchronising the threads. The 1-thread point itself varies by up to 40% between repeats.
- **Batch 64 scales sub-linearly:** 1.59× on 2 threads, then only 1.88× on 6 threads (31% efficiency). Two things cap it. Amdahl's serial part (Python, per-layer dispatch, the single-threaded parts of pooling and reshapes) is one. **Shared resources** are the other: all cores share one L3 and one memory controller, so as more threads compete for bandwidth the per-core speed drops, and turbo clocks fall as more cores are active.
- **8 threads beat 6** at b=64 (2.35×). The 8-thread series passed the "clean" test (repeat spread 1–14%, under 20%), so it is kept. With background processes holding some cores, two extra SMT threads fill stalls the 6 compute threads leave. On an idle machine this gain would usually be small.
- **Methodology note.** A first version changed `torch.set_num_threads` inside one process. It produced a non-monotonic curve, with b=64 slower on 2 threads than on 1, and 64 ms at 6 threads against 42 ms measured in task 3. Resizing the OpenMP pool mid-process does not reliably take effect. The reported numbers come from isolated processes; the earlier run was discarded.

## Task 5: roofline

**Published peaks** (config `roofline`, plotted as the roof):

| quantity | value | how |
|---|---|---|
| peak FP32 compute | **422.4 GFLOP/s** at 2.2 GHz base (748.8 at the 3.9 GHz all-core turbo) | 6 cores × 2.2 GHz × **32 FLOP/cycle**: two 256-bit FMA units × 8 FP32 lanes × 2 FLOP per FMA |
| peak DRAM bandwidth | **41.8 GB/s** | DDR4-2666 × 2 channels × 8 bytes = 42.7 GB/s raw; 41.8 GB/s is Intel's "Max Memory Bandwidth" |
| ridge point | **10.1 FLOP/byte** (base clock) | peak FLOP/s / peak bandwidth |

Sources: Intel ARK, *Intel Core i7-8750H Processor* (cores, 2.20 GHz base / 4.10 GHz max turbo, 9 MB cache, DDR4-2666, 2 channels, 41.8 GB/s), ark.intel.com product 134906. *Intel 64 and IA-32 Architectures Optimization Reference Manual*, Skylake client microarchitecture chapter (two FMA-capable 256-bit ports → 32 single-precision FLOP/cycle; Coffee Lake uses the same core). WikiChip, *Core i7-8750H* (3.9 GHz turbo with 5–6 active cores). The base-clock roof is used for classification, because sustained AVX2 FMA code runs below the non-AVX turbo clocks.

**Measurements** (6 threads, median of 3 repeats; `results/roofline.csv`):

| workload | p50 | achieved | intensity (FLOP/B) | **class** |
|---|---|---|---|---|
| matmul n=128 | 0.022 ms | 191 GFLOP/s | 21.3 | compute-bound |
| matmul n=256 | 0.153 ms | **220 GFLOP/s** (52% of base peak) | 42.7 | compute-bound |
| matmul n=512 | 1.28 ms | 210 GFLOP/s | 85.3 | compute-bound |
| matmul n=1024 | 13.2 ms | 163 GFLOP/s | 171 | compute-bound |
| matmul n=2048 | 114 ms | 151 GFLOP/s | 341 | compute-bound |
| add N=65,536 (0.75 MB) | 0.025 ms | 32.0 GB/s | 0.083 | memory-bound (L2/L3-resident) |
| add N=262,144 (3 MB) | 0.049 ms | **64.4 GB/s** (> DRAM peak: served from L3) | 0.083 | memory-bound (L3-resident) |
| add N=1,048,576 (12 MB) | 1.08 ms | 11.7 GB/s | 0.083 | memory-bound (DRAM) |
| add N=4,194,304 (48 MB) | 5.17 ms | 9.7 GB/s | 0.083 | memory-bound (DRAM) |
| add N=16,777,216 (192 MB) | 26.6 ms | 7.6 GB/s | 0.083 | memory-bound (DRAM) |
| add N=33,554,432 (384 MB) | 54.2 ms | 7.4 GB/s | 0.083 | memory-bound (DRAM) |
| **CNN, batch 1** | 3.45 ms | 17.4 GFLOP/s | 13.1 | compute-bound on paper; in practice **overhead-bound** |
| **CNN, batch 128** | 90.4 ms | 85.1 GFLOP/s | 98.1 | **compute-bound** |

The CNN costs come from forward hooks on every conv and linear layer: 60.1 MFLOP per image (2 × MACs), 3.99 MB of FP32 weights, and 0.58 MB of layer inputs and outputs per image.

![roofline](results/roofline.png)

**Classification and what it shows.**
- **Matmul is compute-bound** at every size: its intensity n/6 FLOP/B is above the ridge from n=128 on. It reaches 52% of the base-clock FP32 peak at n=256–512. That is typical for MKL SGEMM on a laptop under background load, and turbo can run below base under sustained AVX2. Large n drops to 151 GFLOP/s, because the 48 MB working set no longer fits in L3 and blocking has to stream from DRAM.
- **Element-wise add is memory-bound** at 1/12 FLOP/B, about 120× left of the ridge. Its "bandwidth" depends on where the data lives. Arrays that fit in L3 (3 MB) give 64 GB/s, *above* the DRAM roof, because they never touch DRAM. Once the 3 arrays exceed the 9 MB L3, bandwidth falls to **7.4–11.7 GB/s**, 18–28% of the published 41.8 GB/s. The published figure is a theoretical channel peak. A single `torch.add` call also cannot reach it on this laptop: the write stream adds hidden read-for-ownership traffic (a real 4·4·N bytes against the 3·4·N counted), and Chrome and Telegram were using the memory system at the same time.
- **The CNN at batch 128 is compute-bound:** 98 FLOP/B, 10× right of the ridge, at 85 GFLOP/s, which is 20% of the roof. The convolutions are well-shaped GEMMs, but every layer boundary (ReLU, pooling, reshapes) is a separate memory-bound pass in eager PyTorch.
- **The CNN at batch 1 sits just right of the ridge** (13.1 FLOP/B), so it is compute-bound by intensity. But it achieves only **17 GFLOP/s, 4% of the roof**, and is limited by neither roof. It is **latency- and overhead-bound**: dispatching about a dozen operators through Python and the dispatcher, plus thread wake-ups, costs more than the 60 MFLOP of math. Its 4 MB of weights also stay in L3 between calls, so its real DRAM traffic is far below the 4.57 MB counted. This is why ORT, with a fused static graph, is 5–7× faster on exactly the same FLOPs (tasks 3 and 7). Batching, a leaner runtime or fusion help here; a faster memory system would not.

## Task 6: energy and carbon (CodeCarbon)

CodeCarbon 2.4.2 `OfflineEmissionsTracker(country_iso_code="POL")`, through the Lab 7 `energy_meter`, all on the CPU (6 threads, HIGH priority; `results/energy.json`):

| run | what | time | energy | CO₂eq |
|---|---|---|---|---|
| **training** | `Net([32,64,128,144])` from scratch, 1 epoch over 55,000 images (Adam, batch 128, seed 42), val acc after it 89.32% | 116.3 s | **9.17 × 10⁻⁴ kWh** (CPU 7.27e-4 + RAM 1.90e-4) | **0.581 g** |
| **inference** | the trained baseline over the 10k test set × 5 = 50,000 images, batch 1000 (test acc 93.22%) | 32.2 s | **2.54 × 10⁻⁴ kWh** (CPU 2.01e-4 + RAM 0.53e-4) | **0.161 g** |

That is 0.060 J per training image and 0.018 J per inference image, a ratio of 3.3×, close to the usual ~3× FLOPs of forward + backward against forward only. The grid intensity is CodeCarbon's offline value for Poland, 0.633 kg CO₂eq/kWh.

**Why these are estimates, not measurements:**
- **No power was measured.** On Windows CodeCarbon has no RAPL access, and Intel Power Gadget is not installed, so it falls back to a **constant CPU power = 50% of TDP = 22.5 W** (`cpu_power_w` in the JSON). The kWh figure is therefore *wall time × 22.5 W* plus a RAM estimate from installed memory. Two runs of equal length get the same energy whether the CPU was busy or idle.
- **The whole machine is not counted.** Screen, SSD, chipset, VRM losses and the power-supply efficiency are left out. On the other hand, background apps share the same CPU time.
- **Carbon uses an average intensity.** It is a yearly country-average grid factor, not the marginal or hourly intensity of the electricity actually used. Poland's grid is coal-heavy, and its intensity varies by hour and season.
- **One short run.** A single epoch and a few passes of inference, with no repeats. The numbers show orders of magnitude (≈ 1 Wh, ≈ 0.5 g), not precise values.

## Task 7: PyTorch vs ONNX Runtime under the same protocol

Batch 1, 6 threads, HIGH priority, the same input, **10 interleaved rounds**, with the order alternating so neither backend always runs first. Each round is warm-up 10 + 100 calls per backend. Both backends give the same outputs: the max |logit difference| on 256 test images is 5.7 × 10⁻⁶ (`results/compare_ort.json`, `compare_rounds.csv`).

| per-round p50 (10 rounds) | median | mean ± std | 95% CI of the mean | min–max (run-to-run spread) | pooled p99 (1000 calls) |
|---|---|---|---|---|---|
| PyTorch FP32 | 1.924 ms | 1.921 ± 0.210 ms | [1.770, 2.071] | 1.651–2.378 ms (range 0.727) | 2.78 ms |
| ONNX Runtime FP32 | 0.383 ms | 0.374 ± 0.020 ms | [0.360, 0.388] | 0.338–0.394 ms (range 0.056) | 0.522 ms |

![PyTorch vs ORT](results/compare_ort.png)

- Difference of means **1.547 ms**: ORT is **5.1× faster**.
- **Welch's t-test** on the 10 + 10 round p50s gives t = 23.2, **p = 1.9 × 10⁻⁹**.
- The **95% CIs do not overlap**.
- The difference (1.55 ms) is **2.1× larger than the largest run-to-run range** of either backend (0.73 ms, PyTorch).

**Verdict: the difference far exceeds run-to-run variation.** The slowest ORT round (0.394 ms) is still 4.2× faster than the fastest PyTorch round (1.651 ms). The result agrees with Lab 8 (4.7×, 0.46 vs 2.14 ms), measured on another day with a different protocol. PyTorch's rounds vary 13× more in absolute terms than ORT's (range 0.727 vs 0.056 ms), because a longer call with more operator dispatches has more chances to be interrupted by a background thread.

---

## Assumptions and limitations

- One laptop, wall-clock time, turbo boost on, background apps running (see the protocol deviation). The per-script load checks make the effect visible; they do not remove it.
- `psutil` cannot report the turbo clock on Windows, so the frequency cannot be tied to individual measurements.
- The roofline uses published peaks, not a measured STREAM or LINPACK ceiling. The add kernel's counted bytes (3·4·N) ignore write-allocate traffic.
- CodeCarbon numbers are model-based estimates (see task 6).
