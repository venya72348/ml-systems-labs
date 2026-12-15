# Individual project: status

**Bilingual, Dialect-Robust On-device Keyword Spotting (English + Ukrainian)**
Veniamin Vyrovyi, ID 72348. Proposal: [`lab06/PROPOSAL.md`](../lab06/PROPOSAL.md). Overview and reproduction: [`README.md`](README.md).

_Last updated: 2026-12-15_

## Done

- Proposal written (Lab 6): problem, datasets, 22-class bilingual setup, success metrics, deployment constraints (latency ≤ 50 ms on CPU including features, size ≤ 5 MB), risks.
- **English data pipeline fixed and rebuilt.** The earlier build read the bare YAML keywords `yes`/`no`/`on`/`off` as booleans (8 classes instead of 12), and a later `--force` rebuild was interrupted, which left train arrays of different lengths. The keywords are now quoted in `configs/kws.yaml`, and the rebuild passes validation: 12 classes, 36,923 / 4,443 / 4,888 train / val / test clips (`results/validation_report.md`).
- **English FP32 baseline trained** (DS-CNN, 4 depthwise-separable blocks, log-mel front-end inside the model): **test accuracy 95.03%**, macro-F1 0.950. It stopped early at epoch 22 (best epoch 16). Weakest classes: `_unknown_` 88.5%, `down` 91.1%, `off` 91.3% (`results/metrics.json`, `confusion_and_curve.png`).
- **Benchmarked with the Lab 9 protocol** (`src/bench.py`: CPU, 1 thread, batch 1, warm-up 10 + 100 calls, 3 repeats, HIGH priority, background load checked first). End-to-end, from raw 1 s waveform to label, **p50 3.05 ms, p99 4.46 ms**; the log-mel front-end is 0.42 ms of it. **23,180 parameters, 0.15 MB checkpoint.** Both deployment constraints are met with a wide margin: 11× under the latency limit at p99 and 33× under the size limit (`results/bench.json`).
- **Serving prototype** (`src/serve.py`, FastAPI, as in Lab 10): `POST /predict` takes a WAV upload or a JSON float array, validates it (16 kHz, mono, 0.25–1 s, values in [−1, 1]), returns HTTP 400 for bad input, and logs each request to JSONL. `GET /health`. **13 tests pass** (`tests/test_serve.py`).
- **Hardened (Lab 11, [`HARDENING.md`](HARDENING.md)):** the corruption and slice tests found that background noise at 0 dB SNR (78.1%) and quiet input at gain ×0.1 (80.2%) were the worst conditions. A 2-epoch fine-tune with SNR 0–20 dB and gain augmentation raises them to 84.0% and 92.2%, with clean accuracy 94.97% (−0.06 pp). `serve.py` now serves `kws_dscnn_fp32_hardened.pt`, and 13 tests pass.
- **Ukrainian vocabulary explored** (`src/ua_explore.py`, MSWC Ukrainian metadata; it now also reads the mirror's `splits.tar.gz`): see the finding below.

## Finding that changes the plan: Ukrainian command words

The proposal assumed 10 Ukrainian *command* words. MSWC Ukrainian does not contain enough of them (`results/ua_word_counts.csv`, clips / distinct speakers):

| word | clips | speakers | | word | clips | speakers |
|---|---|---|---|---|---|---|
| так (yes) | 419 | 89 | | назад (back) | 12 | 9 |
| два (two) | 120 | 46 | | вгору (up) | 11 | 10 |
| добре (okay) | 102 | 42 | | праворуч (right) | 7 | 7 |
| один (one) | 82 | 50 | | вниз (down) | 6 | 5 |
| три (three) | 78 | 34 | | ні, стоп, вперед, ліворуч, увімкни, вимкни, старт, відкрий, закрий | 0 | 0 |
| далі (next) | 41 | 23 | | | | |

Only **6 candidates reach about 40 clips**. Most direct counterparts of the English commands (ні, стоп, ліворуч, вперед) **do not occur at all**, because MSWC is cut from read Common Voice sentences, where imperatives are rare. The 50 most frequent words (`results/ua_top_words.csv`, all ≥ 132 clips) are function words (тому, про, для, але, …).

**Decision needed:**
- (a) use the 6 available words plus 4 frequent non-command words (keywords, not commands);
- (b) record a small own set of command words, which is the proposal's original fallback and needs speakers and consent;
- (c) reduce the Ukrainian part to 6 classes.

## In progress

- Choosing among (a), (b) and (c) above, then building the Ukrainian MSWC subset.

## Next steps

1. Fix the Ukrainian word list, build the subset, extend the model to 12 + N classes.
2. Download the Common Voice Ukrainian `validated.tsv` (it needs a Common Voice account), run `ua_explore.py --cv-tsv` to measure accent-label coverage, then build the accent/dialect test set from Common Voice accent labels (plan from 2026-12-01 unchanged: groups as in the proposal, merged or flagged low-confidence when there are too few speakers).
3. int8 post-training quantization; per-language and per-group accuracy before and after.
4. Re-run `bench.py` and the serving tests on the bilingual and int8 models.
5. Report with the compression-fairness analysis.
