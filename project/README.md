# Individual project: on-device keyword spotting (English + Ukrainian)

Veniamin Vyrovyi, ID 72348. Proposal: [`../lab06/PROPOSAL.md`](../lab06/PROPOSAL.md). Progress and open decisions: [`STATUS.md`](STATUS.md). Robustness hardening (Lab 11): [`HARDENING.md`](HARDENING.md).

Current stage: an **English 12-class baseline** on Google Speech Commands v2 (10 keywords + `_silence_` + `_unknown_`), trained, benchmarked against the deployment constraints and served by a FastAPI prototype. The Ukrainian part is at the vocabulary-selection stage. Every number below comes from a file in `results/` written by the scripts in `src/`.

## Hardware and backend

| | |
|---|---|
| Training | NVIDIA GTX 1050 Ti (4 GB), CUDA 12.1, PyTorch 2.3.1 + torchaudio 2.3.1, mixed precision (AMP) |
| Benchmark and serving | Intel Core i7-8750H CPU, **1 thread, batch 1** (the deployment setting of the proposal), HIGH process priority, background load recorded in `results/hardware.json` |
| Serving | FastAPI 0.111.0 + uvicorn 0.30.1, PyTorch eager on the CPU |

## Files and how to reproduce

| Path | What |
|---|---|
| `configs/kws.yaml` | seed, dataset, splits, features, augmentation, model, training, latency settings |
| `src/kws_common.py` | config loading, log-mel front-end, DS-CNN model |
| `src/data_pipeline.py` | Speech Commands v2 → speaker-safe 12-class int16 arrays plus a validation report |
| `src/train.py` | training, evaluation, `metrics.json`, confusion matrix, learning curve |
| `src/bench.py` | Lab 9 benchmark protocol vs the constraints → `results/bench.json` |
| `src/serve.py`, `tests/test_serve.py` | FastAPI prototype (Lab 10 milestone) and its tests |
| `src/ua_explore.py` | Ukrainian MSWC word and speaker counts → `results/ua_*.csv` |
| `models/kws_dscnn_fp32.pt` | trained FP32 checkpoint (0.15 MB) |
| `src/robustness.py`, `configs/kws_hardened.yaml`, `models/kws_dscnn_fp32_hardened.pt` | Lab 11 hardening: corruption test, error slices, the noise/gain-augmented fine-tune that `serve.py` now serves ([`HARDENING.md`](HARDENING.md)) |

```bash
.venv\Scripts\activate
# 1. download http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz, extract to data/speech_commands/
python project/src/data_pipeline.py        # --force to rebuild (processed arrays in data/, git-ignored)
python project/src/train.py                # about 13 min on the GTX 1050 Ti; --force to retrain
python project/src/bench.py
pytest project/tests
uvicorn serve:app --app-dir project/src --port 8020
python project/src/ua_explore.py           # downloads only MSWC metadata (a few MB)
```

## Data

`results/validation_report.md`: **PASS**, 12 classes. Splits follow the official speaker-disjoint Speech Commands lists: **36,923 train, 4,443 validation, 4,888 test** clips. `_unknown_` is subsampled to the mean keyword-class size. `_silence_` is 1 s crops of the background-noise files, split 80/10/10 *in time*, so no noise sample appears in two splits.

## Baseline result (`results/metrics.json`)

| | |
|---|---|
| model | DS-CNN-S (64 channels, 4 depthwise-separable blocks), 40-band log-mel front-end **inside the model** |
| **test accuracy** | **95.03%** (macro-F1 0.950); best validation 95.03% at epoch 16, early stop at 22 |
| weakest classes | `_unknown_` 88.5%, `down` 91.1%, `off` 91.3%, `on` 93.9% |
| strongest | `_silence_` 100%, `left` 98.1%, `stop` 97.3%, `no` 97.0% |

![confusion matrix and learning curve](results/confusion_and_curve.png)

## Benchmark vs deployment constraints (`results/bench.json`)

Lab 9 protocol: raw 16 kHz 1 s waveform in, label out; warm-up 10 + 100 timed calls, **3 repeats**, median across repeats (min–max in brackets), seed 42, HIGH priority. The background load before the run was 7.2%.

| stage | p50 | p95 | p99 |
|---|---|---|---|
| **end to end** | **3.05 ms** (2.94–3.27) | 3.83 ms | **4.46 ms** (3.72–6.09) |
| log-mel front-end only | 0.42 ms | 0.58 ms | 0.66 ms |
| network only | 2.94 ms | 3.25 ms | 3.50 ms |

| constraint (proposal) | limit | measured | met |
|---|---|---|---|
| latency, CPU, including features | ≤ 50 ms | p50 3.05 ms / p99 4.46 ms | ✓ (11× margin at p99) |
| model size | ≤ 5 MB | 0.15 MB checkpoint, 23,180 parameters | ✓ |
| accuracy (English) | ≥ 90% | 95.03% | ✓ |

![latency histogram](results/bench_latency_hist.png)

The front-end is 14% of the median latency. The large margins leave room for the bilingual 22-class model and make int8 quantization a fairness experiment rather than a necessity.

## Serving prototype (`src/serve.py`)

- `POST /predict` accepts **either** a multipart WAV upload (field `file`) **or** JSON `{"samples": [...]}`.
- Input must be 16 kHz, mono, 0.25–1.0 s (4,000–16,000 samples), with finite values in [−1, 1]. Shorter clips are zero-padded as in the data pipeline. Anything else (8 kHz, stereo, 2 s, a non-WAV file, NaN, wrong content type) returns **HTTP 400** with a message.
- `GET /health` reports the model version (sha256 prefix) and the classes.
- The model loads once at startup and runs with 1 thread.
- Every prediction is appended to `logs/requests.jsonl` (git-ignored): time, input sha256, prediction, confidence, latency, clip duration and RMS. No audio is stored.
- `pytest project/tests`: **13 passed**.

## Ukrainian vocabulary (`results/ua_word_counts.csv`, `ua_top_words.csv`)

MSWC Ukrainian has enough clips (≥ 40) for only **6 command-like words**: так 419, два 120, добре 102, один 82, три 78, далі 41. назад, вгору, праворуч and вниз have 6–12 clips each, and ні, стоп, вперед, ліворуч, увімкни, вимкни, старт, відкрий and закрий do not occur. The options and the decision needed are in [`STATUS.md`](STATUS.md). Common Voice accent-label coverage, which the dialect test set needs, is not measured yet: it requires the Common Voice Ukrainian `validated.tsv` (`ua_explore.py --cv-tsv`).
