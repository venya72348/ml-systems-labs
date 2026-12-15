# Lab 10: Deployment and MLOps

Veniamin Vyrovyi, ID 72348. Reading: Reddi, *Machine Learning Systems*, Ch. 13, §13.3 (CI/CD, monitoring).

The Lab 9 model is deployed as a REST service. The surrounding pieces are tests, a CI workflow, a load test, request logging, drift detection with alerts, and a retraining policy. Every number below comes from a file in `results/` written by the scripts in `src/` (or from `models/model_card.json`).

## Hardware and backend

| | |
|---|---|
| Machine | the Lab 9 laptop: Intel Core i7-8750H (6 cores / 12 threads), 15.9 GB RAM, Windows 10, on AC power (`results/hardware.json`) |
| Service | FastAPI 0.111.0 + Pydantic 2.13.5 on uvicorn 0.30.1, **1 worker**, HIGH process priority |
| Model runtime | ONNX Runtime 1.18.0, CPUExecutionProvider, `intra_op_num_threads=6` (as in the Lab 9 protocol), all graph optimisations |
| Load generator | Locust 2.28.0, headless, on the **same laptop**, HIGH priority |
| CI | GitHub Actions, `ubuntu-latest`, Python 3.11, CPU-only torch wheels |

### Protocol deviation

As in Lab 9, Chrome and other apps stayed open. The background CPU, measured right before each step and stored in `results/hardware.json` → `load_checks`, was **9.0% before the load test** (Windows Defender 4.5%) and 7.1–22.8% before the two drift-demo runs (same results both times). Mitigation: the uvicorn server and Locust run at **HIGH priority**, and every concurrency level is a separate 30 s run with statistics reset after the ramp-up. The 3-repeat median from Lab 9 was not applied to the HTTP runs, because one Locust run already contains 5,000–8,000 requests. **Expected effect:** background threads preempt mostly the tail, so **p99 is inflated more than p50**. At high concurrency the queueing delay (hundreds of ms) dwarfs the effect.

## Files and how to reproduce

| Path | What |
|---|---|
| `configs/lab10.yaml` | model paths, input schema and normalisation constants, regression threshold, log settings, drift thresholds and scenarios, load-test settings |
| `models/baseline.onnx`, `models/model_card.json` | **the artifact** (task 1): ONNX file served (kept in git: CI and Docker need it), sha256 of the ONNX and of its source checkpoint, accuracy and schema. `models/baseline.pt` is a regenerated, git-ignored copy of `lab07/models/baseline.pt` |
| `src/preprocessing.py` | input schema: normalisation, validation, pixel histogram (no torch) |
| `src/inference.py` | ONNX Runtime wrapper shared by the API, the tests and the drift demo |
| `src/app.py` | task 2: FastAPI service (`/predict`, `/health`, 400 errors, request logging) |
| `src/export_model.py` | task 1: copy the checkpoint, export ONNX, check against PyTorch, write the model card |
| `tests/` | task 3: preprocessing, API, regression and drift tests (51 tests) |
| `src/locustfile.py`, `src/load_test.py` | task 4: Locust user and the uvicorn + Locust driver |
| `../.github/workflows/lab10-ci.yml`, `requirements-ci.txt` | task 5: CI |
| `src/drift.py`, `RETRAINING_POLICY.md` | task 6: KS + PSI drift detection, simulation, retraining trigger |
| `Dockerfile`, `requirements-serve.txt`, `.dockerignore` | optional: container image (ORT only, no torch) |
| `src/run_all.py` | export → pytest → load test → drift demo, with a load check before each step |
| `logs/requests.jsonl` | live request log (git-ignored); `results/demo_requests.jsonl` is the demo log written by `drift.py --simulate` (git-ignored, regenerated) |

```bash
.venv\Scripts\activate
python lab10/src/run_all.py                          # about 4 min
pytest lab10/tests                                   # what CI runs
uvicorn app:app --app-dir lab10/src --port 8010      # serve; then POST http://127.0.0.1:8010/predict
docker build -t lab10-fmnist lab10 && docker run --rm -p 8010:8010 lab10-fmnist
```

---

## Task 1: final model artifact and schemas

| | |
|---|---|
| Model | Lab 7 FP32 baseline CNN `Net([32, 64, 128, 144])`, 997,434 parameters: the Lab 9 benchmark model and Lab 8's Cloud recommendation |
| Served file | `models/baseline.onnx` (opset 17, dynamic batch), 3.99 MB, **version `f1b24ec3e787`** = first 12 hex digits of its sha256 |
| Check | ONNX Runtime vs PyTorch on 256 test images: max \|logit diff\| 5.7 × 10⁻⁶; full 10k test accuracy through ORT **93.22%** (= Lab 8) |
| Provenance | `models/model_card.json`: sha256 of the ONNX file and of `models/baseline.pt` (copy of `lab07/models/baseline.pt`), creation date, versions |

**Input schema:** `{"image": [[float × 28] × 28]}`, one 28×28 grayscale image, float32, **normalised exactly as in training** (Labs 3–9, `lab07/src/common.py`):

`x_norm = (pixel / 255 − 0.2860) / 0.3530`, so every valid value lies in **[−0.8102, 2.0227]** (black … white), with ±0.001 tolerance for rounding.

**Output schema:** `{"label": 0–9, "class_name": str, "confidence": float, "probabilities": [10 floats, softmax, sum 1], "model_version": str, "latency_ms": float}`. The class names are those of Fashion-MNIST (T-shirt/top … Ankle boot).

## Task 2: REST service (FastAPI)

`src/app.py`:
- the model is loaded **once** in the FastAPI **lifespan** handler and shared by all requests;
- `GET /health` → `{"status": "ok", "model_version", "model_sha256", "uptime_s"}`, or 503 before the model is loaded;
- `POST /predict` validates input with **Pydantic** in strict mode (`"0.5"` as a string, `true` and `null` are not numbers; no extra fields), then checks **shape**, **NaN/inf** and **value range** against the schema. Every request-validation error, including malformed JSON, is returned as **400**, not FastAPI's default 422, with a readable message:

```json
{"error": "invalid input",
 "detail": [{"loc": ["body", "image"], "msg": "Value error, expected shape (28, 28), got (27, 28)", "type": "value_error"}]}
```

- every successful prediction is appended to the request log (task 6), and an `X-Process-Time-Ms` header reports the server-side time.

## Task 3: tests (pytest)

`pytest lab10/tests` gives **51 passed** (`results/pytest_output.txt`):

| file | what is tested |
|---|---|
| `test_preprocessing.py` (20) | normalisation end points (0 → −0.8102, 255 → 2.0227), uint8 and float paths agree, denormalise inverts normalise, rejects wrong shapes (5 cases), NaN / ±inf, out-of-range values, raw 0–255 pixels and non-numeric input, histogram counts, softmax; **plus a check that the serving constants equal the training constants parsed from `lab07/src/common.py`** |
| `test_api.py` (22) | `TestClient` with the lifespan: `/health`; served model sha256 = model card; valid prediction (10 probabilities, sum 1, label = argmax); integers accepted; **400** for wrong shape (4 cases + message), out of range (3), non-numeric (6: string, numeric string, null, list, object, bool), NaN, missing or extra field, malformed JSON; one log line per successful request and none for rejected ones |
| `test_regression.py` (3) | the threshold in the config equals **Lab 8 accuracy − 0.02**, read from `lab08/results/variants_table.csv` (0.9322 − 0.02 = **0.9122**); **accuracy on 1000 fixed test images** (seed 42) through the served runtime is **93.60% ≥ 91.22%**; the HTTP path and the direct runtime give the same labels and probabilities on 20 images |
| `test_drift.py` (6) | PSI = 0 for identical data and grows with shift; no alert on same-distribution data, alert on a shift; retraining trigger after 3 consecutive alert days and after an accuracy drop above 5 pp |

## Task 4: load test (Locust)

`src/load_test.py` starts `uvicorn app:app` with one worker, runs a discarded 10 s warm-up at 1 user, then runs **headless Locust at 1, 10, 50 and 100 concurrent users**. Each run starts all users within about 1 s, resets the statistics after the ramp-up, and lasts 30 s. Users send real normalised test images back to back with no think time, so this is a closed-loop load. Latency is client-side, measured by Locust; the "server" columns come from the service's own request log (validation + ORT + softmax inside the handler). See `results/load_test.csv` and `results/locust/u*_stats.csv`.

| users | requests | failures | **RPS** | **p50** | **p95** | **p99** | max | server-side p50 / p99 |
|---|---|---|---|---|---|---|---|---|
| 1 | 4,965 | 0 | 160 | **6 ms** | 7 ms | 10 ms | 64 ms | 0.84 / 1.28 ms |
| 10 | 7,287 | 0 | 235 | **40 ms** | 59 ms | 75 ms | 128 ms | 1.53 / 4.38 ms |
| 50 | 7,794 | 0 | **251** | **190 ms** | 220 ms | 280 ms | 464 ms | 2.41 / 6.91 ms |
| 100 | 6,440 | 0 | 207 | **420 ms** | 780 ms | 860 ms | 1,384 ms | 2.12 / 18.9 ms |

Locust reports percentiles rounded to 1 ms below 100 ms and to 10 ms above.

![load test](results/load_test.png)

**Comparison with the Lab 9 offline numbers** (same model, same 6 ORT threads, batch 1, `lab09/results/compare_ort.json`, pooled over 1000 calls):

| | p50 | p99 |
|---|---|---|
| Lab 9 offline, **ONNX Runtime** (the served runtime) | **0.376 ms** | 0.522 ms |
| Lab 9 offline, PyTorch eager | 1.93 ms | 2.78 ms |
| Lab 10 server-side (validation + ORT + softmax), 1 user | 0.84 ms | 1.28 ms |
| **Lab 10 over HTTP, 1 user** | **6 ms (16× ORT offline)** | 10 ms |
| Lab 10 over HTTP, 100 users | 420 ms | 860 ms |

**Where the gap comes from.**
1. **Serialisation and validation, not the model.** One request carries 784 floats as JSON text, about 7–9 KB. The client encodes it, uvicorn parses the HTTP request, Pydantic parses and type-checks 784 values in strict mode, numpy converts and range-checks them, and the response with 10 probabilities is serialised back. ORT itself is 0.38 ms of the 6 ms, so even the slower PyTorch backend (1.93 ms) would change the single-user latency by only about 25%. Inside the handler, 0.84 − 0.38 ≈ 0.46 ms goes to the schema checks; the rest happens before and after the handler.
2. **HTTP and the Python client.** A TCP round trip on localhost, request and response headers, and Locust's own Python HTTP client, which runs on the same CPU.
3. **Queueing.** One uvicorn worker is one Python process with one GIL. Throughput **saturates at about 235–251 RPS**: 1/250 s = 4 ms of CPU work per request, mostly the JSON and validation in item 1. Beyond that, more users only make the queue longer, as **Little's law** predicts: L = λ·W gives 50 users / 251 RPS = 199 ms ≈ measured p50 190 ms, and 100 / 207 = 483 ms ≈ mean 477 ms. At 100 users throughput even *drops* (207 RPS). The 100 Locust users, uvicorn's threadpool and ORT's 6 threads per call all compete for 6 cores, and the server-side p99 jumps from 7 to 19 ms.
4. **Offline throughput vs service throughput.** Lab 9 measured 2,990 img/s for ORT at batch 1 offline. The service delivers 251 req/s, **12× less**. Scaling out (several uvicorn workers or replicas behind a load balancer), a binary input format (raw uint8 bytes or base64 instead of JSON floats) and server-side micro-batching would close most of this gap. Faster model kernels would not.

## Task 5: CI (GitHub Actions)

`.github/workflows/lab10-ci.yml` runs on **every push** (and on pull requests or manual dispatch):
1. `actions/checkout@v4`, `actions/setup-python@v5` with Python 3.11 and **pip cache** keyed on `lab10/requirements-ci.txt`;
2. `actions/cache@v4` for `data/FashionMNIST`. On a cache miss, torchvision downloads it during the tests, since `data/` is git-ignored;
3. `pip install -r lab10/requirements-ci.txt` (numpy, scipy, onnxruntime, fastapi, pydantic, httpx, pytest, PyYAML, same pins as `requirements.txt`), then `pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cpu` (CPU wheels, about 200 MB instead of about 2.5 GB for CUDA);
4. `pytest lab10/tests -v`.

**Local check of the recipe:** the same install commands and `pytest lab10/tests` ran in a clean `python:3.11-slim` Linux container, with no `data/` folder and only the files the tests need: **51 passed in 11.9 s** (pytest wall time 13 s, including the Fashion-MNIST download). See `results/ci_local_check.log`.

### How to get one passing and one deliberately failing run

The workflow only runs once it is on GitHub, so these steps are for me to do:

1. **Passing run.** Commit and push Lab 10, including `.github/workflows/lab10-ci.yml`, `lab10/models/baseline.onnx` and `lab10/models/model_card.json`, which the tests need. On GitHub → **Actions** → *lab10-ci*, wait for the green ✓. The first run takes longer because it fills the pip and data caches.
2. **Deliberately failing run.** In `lab10/configs/lab10.yaml`, set the regression gate above what the model can reach:
   ```yaml
   threshold: 0.99              # was 0.9122: deliberately failing CI run
   ```
   ```bash
   git commit -am "lab 10: deliberately failing CI run (regression threshold 0.99)"
   git push
   ```
   Two tests fail: `test_accuracy_on_fixed_1000_images` (93.60% < 99%) and `test_threshold_comes_from_lab08`, which checks that the threshold is Lab 8 accuracy − 0.02. The run turns red ✗.
3. **Back to green:**
   ```bash
   git revert --no-edit HEAD
   git push
   ```
4. Take screenshots of both runs (the run list and the failing test output) and put them in `results/`. Then fill in the placeholders:

| run | commit | result | link / screenshot |
|---|---|---|---|
| passing | *TODO* | ✓ | *TODO: `results/ci_pass.png`, run URL* |
| deliberately failing | *TODO* | ✗ (2 failed, 49 passed) | *TODO: `results/ci_fail.png`, run URL* |

## Task 6: monitoring

**Request log.** Every successful `/predict` appends one JSON line to `logs/requests.jsonl` (path from `$LAB10_LOG`; git-ignored). The drift demo writes its own log, `results/demo_requests.jsonl` (1,500 requests; git-ignored, regenerated by `drift.py --simulate`). Its first line:

```json
{"ts":"2026-12-15T14:52:09.900+00:00","input_sha256":"151ed615…","prediction":5,"class_name":"Sandal","confidence":1.0,
 "latency_ms":1.3275,"model_version":"f1b24ec3e787","input_mean":-0.484317,"input_std":0.754947,"pixel_hist":[640,9,16,…]}
```

Fields: time (UTC), **sha256 of the input** (not the input itself), prediction, confidence, latency, model version, and three **input summaries for drift detection**: per-image mean, per-image std, and a 10-bin histogram of the normalised pixels. No raw pixels are stored. Rejected (400) requests are not logged.

**Drift detection** (`src/drift.py`). Windows of recent requests are compared with a **training reference** of 5,000 training images (seed 42, `results/drift_reference.json`, git-ignored and rebuilt automatically when missing):
- **KS test** (`scipy.stats.ks_2samp`) on the per-image mean and on the per-image std;
- **PSI** on the same two features (10 quantile bins of the reference) and on the pixel-intensity histogram (10 fixed bins);
- **alert if any KS p < 0.01 or any PSI > 0.2**.

**Simulated drift.** For each scenario, `drift.py --simulate` sends 300 test images through the **real API** (`TestClient`, so the request log is written by the service), then checks the last 300 log lines. The shifts are applied to raw [0, 1] pixels and then clipped (`results/drift_table.csv`):

| scenario | shift | KS p (mean) | PSI (mean) | KS p (std) | PSI (pixels) | **alert** | accuracy (300 images) |
|---|---|---|---|---|---|---|---|
| no_drift | none | 0.599 | 0.020 | 0.403 | 0.002 | **no** | 95.3% |
| brightness_mild | +0.05 | 5.7 × 10⁻⁹ | **0.224** | 0.312 | 0.027 | **yes** | 91.0% (−4.3 pp) |
| brightness | +0.25 | 1.0 × 10⁻¹⁰⁶ | **4.73** | 3.2 × 10⁻³² | **6.57** | **yes** | 50.0% (−45 pp) |
| gaussian_noise | σ = 0.2 | 8.2 × 10⁻¹⁰ | **0.295** | 5.6 × 10⁻⁶ | **0.241** | **yes** | 63.0% (−32 pp) |
| inversion | 1 − x | 9.0 × 10⁻²⁷⁴ | **6.89** | 0.288 | **2.48** | **yes** | 21.3% (−74 pp) |

The alerts as they appear in **`results/drift_alerts.log`**:

```
2026-12-15 15:52:11,563 INFO no drift scenario=no_drift window=300 ks_p_mean=5.99e-01 psi_mean=0.020 ks_p_std=4.03e-01 psi_std=0.022 psi_pixels=0.002
2026-12-15 15:52:13,252 WARNING DRIFT ALERT scenario=brightness_mild window=300 ks_p_mean=5.68e-09 psi_mean=0.224 ... reasons=[KS p(input_mean)=5.68e-09<0.01; PSI(input_mean)=0.224>0.2]
2026-12-15 15:52:14,932 WARNING DRIFT ALERT scenario=brightness window=300 ks_p_mean=1.04e-106 psi_mean=4.734 ... reasons=[KS p(input_mean)=1.04e-106<0.01; KS p(input_std)=3.24e-32<0.01; PSI(input_mean)=4.734>0.2; PSI(input_std)=2.209>0.2; PSI(pixels)=6.570>0.2]
2026-12-15 15:52:16,629 WARNING DRIFT ALERT scenario=gaussian_noise window=300 ks_p_mean=8.17e-10 psi_mean=0.295 ... reasons=[KS p(input_mean)=8.17e-10<0.01; KS p(input_std)=5.61e-06<0.01; PSI(input_mean)=0.295>0.2; PSI(input_std)=0.538>0.2; PSI(pixels)=0.241>0.2]
2026-12-15 15:52:18,384 WARNING DRIFT ALERT scenario=inversion window=300 ks_p_mean=8.95e-274 psi_mean=6.895 ... reasons=[KS p(input_mean)=8.95e-274<0.01; PSI(input_mean)=6.895>0.2; PSI(pixels)=2.476>0.2]
```

![drift](results/drift.png)

- **The clean window raises no alert**, and **every shifted window does**. The per-image mean is the most sensitive feature. The KS test even flags a +0.05 brightness shift that costs only 4.3 pp, and that shift only just passes the PSI threshold (0.224). This is the usual trade-off: with 300 requests per window the KS test is very powerful, so in production it will also flag harmless shifts. PSI > 0.2 is the more robust "act on it" signal.
- **Different shifts show up in different features.** Inversion leaves the per-image std unchanged (KS p = 0.29), because flipping 1 − x does not change the spread, but it moves the mean and the pixel histogram enormously. Gaussian noise changes the std most. Monitoring several summaries is what catches all of them.
- **Accuracy shows why it matters:** the model drops from 95.3% to 50% under a +0.25 brightness shift and to 21% under inversion, while still returning confident predictions. Drift detection on inputs is the only early warning when labels arrive late or never.

**Retraining trigger policy:** [`RETRAINING_POLICY.md`](RETRAINING_POLICY.md). Retrain when there is a **drift alert on 3 consecutive days** (one check per day over that day's requests, at least 50 requests) **or an accuracy drop > 5 percentage points** on a labelled sample. It is implemented as `drift.retrain_decision()` and tested. In the simulation, `brightness_mild` (−4.3 pp) would *not* trigger retraining by accuracy, `gaussian_noise` (−32 pp) would, and every alerting scenario would trigger it if it persisted for 3 days.

**Two sources of hidden technical debt** (Sculley et al., *Hidden Technical Debt in Machine Learning Systems*, as discussed in Reddi Ch. 13):

1. **Training/serving skew through duplicated preprocessing constants.** The normalisation `(x/255 − 0.2860) / 0.3530` lives as literals in the training code (`lab07/src/common.py`) and again in the serving config (`configs/lab10.yaml`). Every client must also re-implement it before calling the API. Nothing ties these copies together: if the model is retrained with new statistics, the server keeps accepting the old normalisation and serves silently wrong predictions. The Lab 8 calibration ablation showed un-normalised inputs dropping accuracy to 42%, and here inversion and brightness shifts show how sharply accuracy collapses. *Mitigations in this lab:* a test parses the training source and fails if the constants differ, the range check rejects raw 0–255 pixels, and the drift monitor would catch a client that stopped normalising. *Real fix:* ship the preprocessing **inside the artifact**, either as the first ONNX nodes or as constants in the model card that both training and serving read, so the model accepts raw uint8 pixels.
2. **No model registry: the "version" is a file in git.** `models/baseline.onnx` is versioned only by its sha256 prefix and a hand-written model card. The card does not record the training data, code commit, hyper-parameters or evaluation results in any machine-checkable way, and there is no record of which version served which request beyond the hash in the log. Rollback means "git checkout an older file". Both the drift reference (`results/drift_reference.json`) and the regression threshold are tied to *this* model, but nothing enforces that link. This is the **undeclared-dependency / configuration debt** Sculley describes. *Real fix:* a registry (for example the MLflow model registry, already used in Lab 6) that stores the model, its data and code lineage, metrics, drift reference and threshold as one versioned unit, with the service resolving "production" through the registry.

Other debt noticed but not expanded on: **glue code**, because `export_model.py` reaches through `importlib` into Lab 8 → Lab 7 for `Net`, a small pipeline jungle; and **undeclared consumers** of the request log, because the drift monitor depends on the `pixel_hist` field, so changing the log format silently breaks monitoring.

## Optional: Docker

`docker build -t lab10-fmnist lab10`: `python:3.11-slim` plus only the serving dependencies (`requirements-serve.txt`). The service runs the ONNX file, so the image needs **neither torch nor torchvision**. It runs as a non-root user and has a `HEALTHCHECK` on `/health`. See `results/docker_smoke.json`:

| image size | value |
|---|---|
| `docker image inspect` (compressed content) | **115 MB** (120,535,685 bytes) |
| `docker image ls` (unpacked on disk) | 531 MB |

Smoke test of the running container: `/health` returns ok with the same model sha256 `f1b24ec3e787…`, test image 0 is predicted as "Ankle boot" (true label 9), and a 1×1 image gets HTTP 400.

## Individual project milestone

The deployed KWS prototype (FastAPI, WAV upload or float array) is in [`../project/`](../project/README.md): `project/src/serve.py`, `project/tests/`, and the Lab 9-protocol benchmark `project/results/bench.json`.
