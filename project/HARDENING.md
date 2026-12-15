# KWS model hardening (Lab 11 task 5)

Model: the English 12-class DS-CNN, `models/kws_dscnn_fp32.pt` (95.03% test). Every number below is from `results/hardening/` or `results/hardened/metrics.json`.

## Method

`src/robustness.py` applies each corruption on its own to the 4,888 test clips (seeded) and computes error slices on the clean test set:

| corruption | levels |
|---|---|
| white noise, real background noise | SNR ∞ / 20 / 10 / 5 / 0 dB. The background noise is the **test** time region of `_background_noise_`, never seen in training. |
| volume gain | ×0.1, ×0.5, ×1, ×2 (clipped) |
| time shift | ±100, ±200 ms (zero fill) |
| speed / pitch | ×0.9, ×1.1 (resample) |
| phone band | 16 → 8 → 16 kHz (4 kHz bandwidth) |
| hard clipping | at 50%, 25% of the peak |

The slices are per class, top confusion pairs, per speaker (speakers with ≥ 10 clips), clip RMS quintile, and clip length (padding).

```bash
python project/src/robustness.py                                                   # original model
KWS_CFG=project/configs/kws_hardened.yaml python project/src/train.py --tag hardened --init kws_dscnn_fp32.pt
python project/src/robustness.py --ckpt kws_dscnn_fp32_hardened.pt --tag hardened   # + before/after table
```

## Findings (original model)

| weakness | evidence | drop vs clean 95.03% |
|---|---|---|
| **real background noise at low SNR** | 87.95% at 5 dB, **78.13% at 0 dB**; at 0 dB `_unknown_` falls to 52.3%, and `down`, `off` and `up` to 71–74% | **−16.9 pp** |
| **very quiet input** | **80.18%** at gain ×0.1 | **−14.9 pp** |
| white noise | 83.33% at 0 dB | −11.7 pp |
| hard clipping, time shift | 87.32% at 25% of peak; 89.63% at −200 ms | −7.7 / −5.4 pp |
| phone band, speed ±10% | 93.25%; 93.17% / 93.94% | ≤ 1.9 pp |
| short clips (clean) | < 0.75 s: 81.65% (n = 109); 0.75–1 s: 91.27% (n = 229) | small slice |
| speakers (clean) | 158 speakers with ≥ 10 clips: median 100%, 10th percentile 88.7%, 11.4% of them below 90%; worst 20% (n = 15) | – |
| clean RMS quintiles | 93.5% (quietest) … 96.9% … 92.9% (loudest) | at most −2.1 pp |
| confusions (clean) | off→up 16, down→`_unknown_` 14, go→no 12, down→go 11 | – |

**Most serious weakness: background noise at 0–5 dB SNR,** followed by very quiet input. Both are realistic for an always-on device (kitchen, street, distance to the microphone). Training noise was mixed at a gain of U(0, 0.1), which for a normal-loudness clip rarely goes below about 10 dB SNR, so the model never saw these conditions.

An inference-time fix was considered first. RMS normalisation in front of the model would help the quiet case, but it does not change the SNR. Mapping low-confidence predictions to `_unknown_` turns a wrong keyword into a different wrong label. Neither fixes noise.

## Fix

Targeted augmentation, set in `configs/kws_hardened.yaml` (overrides only the settings below):
- training noise mixed at a **random SNR in [0, 20] dB** (probability 0.8, train-region noise only);
- a **random gain, log-uniform in [0.1, 2]**, on half of the clips.

The model was **fine-tuned 2 epochs from the original checkpoint** (lr 0.001, cosine) with the existing `train.py`, which gained `--init`/`--tag`. The result is saved as `models/kws_dscnn_fp32_hardened.pt`; the original is kept.

## Before / after (test accuracy, `results/hardening/before_after.csv`)

| condition | original | hardened | Δ |
|---|---|---|---|
| **clean** | **95.03%** | **94.97%** | −0.06 pp |
| background noise 20 / 10 dB | 94.17 / 91.20 | 94.37 / 92.78 | +0.2 / +1.6 |
| background noise 5 dB | 87.95 | 90.61 | **+2.7** |
| **background noise 0 dB** | **78.13** | **84.02** | **+5.9** |
| white noise 5 / 0 dB | 89.05 / 83.33 | 91.51 / 87.56 | +2.5 / +4.2 |
| **gain ×0.1** | **80.18** | **92.23** | **+12.0** |
| gain ×0.5 / ×2 | 94.72 / 94.23 | 95.27 / 93.35 | +0.6 / −0.9 |
| clipping 25% / 50% | 87.32 / 93.13 | 88.07 / 92.72 | +0.8 / −0.4 |
| time shift −200 / +200 ms | 89.63 / 92.61 | 90.06 / 92.59 | +0.4 / 0.0 |
| speed ×0.9 / ×1.1 | 93.17 / 93.94 | 93.80 / 93.21 | +0.6 / −0.7 |
| phone band 4 kHz | 93.25 | 92.88 | −0.4 |
| `_unknown_` at 0 dB background | 52.3 | 67.3 | +15.0 |
| clips < 0.75 s (clean) | 81.65 | 86.24 | +4.6 |
| per-speaker 10th percentile (clean) | 88.7 | 89.4 | +0.7 |

![corruptions](results/hardening/corruptions.png)
![slices](results/hardening/slices.png)

- **Clean accuracy drops 0.06 pp,** within the 1 pp budget. Every noise and quiet-input condition improves, and the other changes stay within ±0.9 pp.
- **Constraints still hold.** Architecture and parameters are unchanged (23,180, 0.15 MB checkpoint), and so are the compute and the ≤ 50 ms latency. The `train.py` CPU check gives a median of 3.18 ms end to end (`results/hardened/metrics.json`), so `bench.py` was not re-run. `pytest project/tests` gives **13 passed** with the hardened model.
- **`serve.py` now serves `kws_dscnn_fp32_hardened.pt`.** It is better overall.

## What remains

- **0 dB is still the weak point** (84.0%), and `off`→`up` / `go`→`no` remain the main clean confusions. Next steps would be a longer training run from scratch with this augmentation, or SpecAugment.
- **The speaker tail is unchanged.** Two speakers sit at 20% and 40% on 10–15 clips; possibly label or recording problems, and worth checking by listening.
- **Ukrainian and dialect slices** (per accent group, per language, before and after int8) are not possible until the Ukrainian subset and the Common Voice accent test set exist (`STATUS.md`). The same `robustness.py` slices will be run on them.
