# Model card: Fashion-MNIST CNN (Lab 7 baseline)

Format after Mitchell et al., *Model Cards for Model Reporting* (2019). Numbers come from `results/` (Lab 11) and `lab10/models/model_card.json`.

## Model details

| | |
|---|---|
| Model | CNN `Net([32, 64, 128, 144])`: 3 conv layers and 2 FC layers, 997,434 parameters, FP32 |
| Files | `lab07/models/baseline.pt` (3.8 MB). The served artifact is `lab10/models/baseline.onnx` (version `f1b24ec3e787`). |
| Training | Lab 7: Adam with cosine schedule, 8 epochs, batch 128, seed 42, GTX 1050 Ti |
| Variant | `lab11/models/adv_ft.pt`: fine-tuned 5 epochs with 50% clean + 50% FGSM (ε = 0.03); regenerable, not shipped |
| Author | Veniamin Vyrovyi, ML Systems course (Vistula), 2026 |

## Intended use

- Classifying **28×28 grayscale, centred, single-item product images** into the 10 Fashion-MNIST classes, for course experiments: compression, benchmarking, serving and robustness.
- The input must be normalised as in training, or be a [0, 1] image passed through the `Normalized` wrapper.

## Out-of-scope use

- Real product photos: colour, background, a different scale or several items.
- Any decision about people.
- Safety- or money-relevant automation without a human check.
- Any setting where inputs can be crafted by an adversary (see Security notes).

## Data

| | |
|---|---|
| Source | Fashion-MNIST (Zalando, 2017): 60k train / 10k test, 10 balanced classes |
| Split | 55k train / 5k validation (seed 42) / the official 10k test set |
| Preprocessing | pixel / 255, then (x − 0.2860) / 0.3530 |

## Metrics (10k test set)

| condition | baseline | adversarially trained |
|---|---|---|
| clean | **93.22%** | 92.20% |
| Gaussian noise σ = 0.1 / 0.2 | 85.59% / 60.17% | 91.08% / 78.80% |
| blur radius 1 / 2 | 85.46% / **52.47%** | 85.82% / 55.56% |
| brightness ×0.5 / ×1.5 | 87.44% / 90.65% | 86.67% / 91.51% |
| FGSM ε = 0.02 | 63.02% | 85.09% |
| FGSM ε = 0.05 | 36.25% | 73.71% |
| FGSM ε = 0.1 | 16.81% | 50.25% |

Sources: `results/corruptions_*.csv`, `results/fgsm.csv`. Latency is in Lab 9: ORT on the CPU at batch 1, well under 1 ms.

## Limitations

- **Blur is the main failure mode.** At radius 2, accuracy halves, because the upper-body garments (shirt, T-shirt, pullover, coat) are told apart by fine detail. Those classes are also the weakest on clean data.
- **Narrow input domain.** The model is trained only on clean studio silhouettes. Darker images (×0.5) cost 5.8 pp, and other domain shifts were not tested.
- **Uncalibrated confidence.** The softmax confidence has not been calibrated, and the model has no "none of these classes" output.

## Ethical considerations

- **Low direct risk.** There are no people or personal data in the data set. Fashion-MNIST is a benchmark, not a real catalogue.
- **Possible indirect harm.** If the model were used for product moderation or pricing, its errors would fall unevenly across the confusable garment classes, and that has not been audited for real sellers.

## Security notes

- **Vulnerable to FGSM.** An invisible perturbation of 5/255 per pixel (ε = 0.02) cuts accuracy from 93% to 63%. ε = 0.1 brings it to 17%, below the 10-class level of real use.
- **Mitigation: adversarial training.** It restores 85% at ε = 0.02 and 74% at ε = 0.05, for a cost of 1.0 pp clean accuracy. It also helps against random noise.
- **This is a lower bound on risk.** It was tested only against single-step FGSM, and PGD or other iterative attacks will do better. Rate-limit and validate inputs (Lab 10 does range and shape checks) and treat outputs as untrusted when inputs are user-supplied.

---

# Model card: UCI Adult income classifier (Lab 11 task 3)

| | |
|---|---|
| Model | one-hot + standardised features → logistic regression (scikit-learn 1.5.0); `lab11/src/fairness.py`, not saved |
| Intended use | **teaching fairness auditing only**: predicts whether a 1994 US census record has income > 50K |
| Out of scope | any real decision about a person: credit, hiring, insurance or benefits. The data is 30 years old and US-only. |
| Data | OpenML `adult` v2, 48,842 rows. Stratified split, seed 42: 27,350 train / 6,839 validation / 14,653 test. |
| Features | age, workclass, education-num, marital-status, occupation, relationship, capital-gain, capital-loss, hours-per-week, native-country. `sex` and `race` are **not** features. |
| Metrics | test accuracy **85.46%**, ROC-AUC 0.905, threshold 0.5 |

**Fairness metrics** (test set, `results/fairness_summary.csv`):

| | before | after per-group thresholds |
|---|---|---|
| sex: TPR Female / Male | 53.5% / 60.7% | 57.9% / 59.8% |
| sex: DPD / EOD | 0.169 / 0.072 | 0.153 / 0.062 |
| race (groups with n ≥ 100 and ≥ 30 positives): DPD / EOD | 0.148 / 0.081 | 0.130 / 0.063 |
| accuracy | 85.46% | 85.38% (sex thresholds) / 85.39% (race thresholds) |

**Limitations and ethical considerations:**
- **Proxies.** Removing `sex` does not hide it: the other features predict sex with AUC 0.932, and relationship + marital-status alone reach 0.877.
- **Thresholds need the sensitive attribute.** The mitigation uses sex or race at decision time, which may be unlawful disparate treatment in regulated domains.
- **Not every gap can be closed.** With different base rates, equal TPR and equal FPR cannot both be reached, and a residual FPR gap of 6.2 pp remains for sex.
- **Small groups are unreliable.** Amer-Indian-Eskimo, Other and most sex × race cells have fewer than 30 test positives, so their metrics are not reliable.
- **Historical bias.** The labels encode the 1994 pay gap. A model that matches them reproduces that gap.
