# Lab 11: Robust, secure and responsible AI

Veniamin Vyrovyi, ID 72348. Reading: Reddi Ch. 15 §15.4; Ch. 16 §§16.4–16.7; Ch. 17 §§17.2–17.7.

Every number below comes from a file in `results/`. Model cards: [`model_card.md`](model_card.md). Task 5 (project hardening): [`../project/HARDENING.md`](../project/HARDENING.md).

## Setup and reproduction

| | |
|---|---|
| Model | Lab 7 FP32 CNN `Net([32, 64, 128, 144])`, `lab07/models/baseline.pt` (93.22% test) |
| Input space | Attacks and corruptions act on [0, 1] pixels. The model is wrapped (`common.Normalized`) so the normalisation `(x − 0.2860) / 0.3530` happens inside it, which puts ε in pixel units. |
| Data | Lab 7 loader reused (55k / 5k / 10k, seed 42); full 10k test set |
| Hardware | GTX 1050 Ti (fine-tuning, FGSM), CPU (corruptions); PyTorch 2.3.1, scikit-learn 1.5.0, Pillow 12.3.0 |

| Path | What |
|---|---|
| `configs/lab11.yaml` | corruption levels, FGSM ε and recipe, fairness splits |
| `src/corruptions.py` | task 1 → `results/corruptions_<model>.csv`, `corruptions.png` |
| `src/fgsm.py` | task 2 → `results/fgsm.json`, `fgsm.csv`, `fgsm.png`, `models/{clean_ft,adv_ft}.pt` (git-ignored, 3.8 MB each, regenerable) |
| `src/fairness.py` | task 3 → `results/fairness.json`, `fairness_groups.csv`, `fairness_summary.csv`, `fairness.png` |
| `src/run_all.py` | all steps in order, each cached (`--force` recomputes) |

```bash
python lab11/src/run_all.py      # ~3 min from scratch, seconds when cached
```

## Task 1: corruptions (test accuracy, %)

| corruption | level | baseline | clean fine-tuned | adv. trained |
|---|---|---|---|---|
| none | – | 93.22 | 93.17 | 92.20 |
| Gaussian noise σ | 0.05 / 0.1 / 0.2 | 90.38 / 85.59 / **60.17** | 90.51 / 85.49 / 58.17 | 91.60 / 91.08 / **78.80** |
| blur radius | 1 / 2 | 85.46 / **52.47** | 86.23 / 54.56 | 85.82 / 55.56 |
| brightness | 0.5 / 0.75 / 1.25 / 1.5 | 87.44 / 91.58 / 92.09 / 90.65 | 87.73 / 92.08 / 92.26 / 91.02 | 86.67 / 91.06 / 91.89 / 91.51 |

Source: `results/corruptions_{baseline,clean_ft,adv_ft}.csv`.

![corruptions](results/corruptions.png)

- **Blur radius 2 is the worst corruption** (52.5%). It erases the edges that separate shirt, T-shirt, pullover and coat, and no model recovers it.
- **Noise collapses accuracy only at σ = 0.2** (60.2%). Brightness costs at most 5.8 pp, at factor 0.5.
- **Adversarial training also helps against random noise** (78.8% at σ = 0.2), but not against blur or darkening.

## Task 2: FGSM attack and adversarial training (test accuracy, %)

**Attack:** `x_adv = clip(x + ε·sign(∇ₓCE), 0, 1)`, white-box.

**Fair comparison:** both new models are **fine-tuned from the baseline with the same recipe**: 5 epochs, Adam with lr 3·10⁻⁴ and cosine schedule, batch 128, seed 42, identical batch order. In the adversarial run, the second half of every batch is FGSM at ε = 0.03, generated from the current weights. Training took 56 s and 75 s on the GPU (`fgsm.json`).

| model | clean | ε 0.01 | ε 0.02 | ε 0.05 | ε 0.1 |
|---|---|---|---|---|---|
| baseline | **93.22** | 78.70 | 63.02 | 36.25 | 16.81 |
| clean fine-tuned | 93.17 | 77.09 | 60.42 | 37.18 | 20.43 |
| **adversarially trained** | 92.20 | **88.61** | **85.09** | **73.71** | **50.25** |

Source: `results/fgsm.csv`.

![fgsm](results/fgsm.png)

**Trade-off.**
- **The baseline is very fragile:** a change of about 5/255 per pixel (ε = 0.02) costs 30 pp. The clean fine-tuned model is just as fragile, so the gain comes from the adversarial examples, not from the extra epochs.
- **Adversarial training costs 1.0 pp of clean accuracy and gains 22–37 pp for ε = 0.02–0.1.** The adversarial half of each batch forces wider margins around the training points, and that capacity is taken from fine clean distinctions.
- **It is worth it wherever inputs can be manipulated.** FGSM is the weakest attack, though: PGD would give lower robust numbers, so these are an upper bound.

## Task 3: fairness on UCI Adult

**Model:** logistic regression (one-hot + standardised features). `sex` and `race` are **excluded from the features** and used only for evaluation; `fnlwgt` and `education` are also dropped.

**Splits** (stratified, seed 42): 27,350 train / 6,839 validation / 14,653 test.

**Result:** test accuracy **85.46%**, AUC 0.905.

**Definitions:** DPD = max − min positive rate. EOD = max(TPR gap, FPR gap). A group is low-confidence if n < 100 or it has fewer than 30 positives.

**Per group, before mitigation** (test set; the sex × race table is in `results/fairness_groups.csv`):

| attribute | group | n | accuracy | positive rate | TPR | FPR |
|---|---|---|---|---|---|---|
| sex | Female | 4,857 | 93.0% | 7.8% | 53.5% | 2.0% |
| | Male | 9,796 | 81.7% | 24.7% | 60.7% | 9.2% |
| race | White | 12,455 | 84.8% | 20.3% | 60.2% | 6.8% |
| | Black | 1,471 | 91.3% | 9.2% | 52.1% | 3.0% |
| | Asian-Pac-Islander | 461 | 81.3% | 24.1% | 59.8% | 10.5% |
| | Amer-Indian-Eskimo (low conf.) | 138 | 89.1% | 8.7% | 42.9% | 2.6% |
| | Other (low conf.) | 128 | 89.8% | 7.0% | 35.7% | 3.5% |
| sex × race | Female / Black | 709 | 95.3% | 3.9% | 44.4% | 1.2% |

**Mitigation: per-group thresholds for equal TPR.** The thresholds are chosen on the validation set so that each group's TPR matches the overall validation TPR of 0.588:
- sex: Female 0.43, Male 0.51
- race: Black 0.39, White 0.51, …

| attribute | variant | accuracy | DPD | TPR gap | EOD | EOD (confident groups) |
|---|---|---|---|---|---|---|
| sex | before | 85.46% | 0.169 | 0.072 | 0.072 | 0.072 |
| sex | per-group thresholds | 85.38% | 0.153 | **0.019** | 0.062 | 0.062 |
| race | before | 85.46% | 0.171 | 0.245 | 0.245 | 0.081 |
| race | per-group thresholds | 85.39% | 0.197 | 0.342 | 0.342 | **0.063** |

Source: `results/fairness_summary.csv`.

![fairness](results/fairness.png)

- **Sex:** the TPR gap shrinks from 7.2 to 1.9 pp for −0.08 pp accuracy. EOD falls less (0.062), because the FPR gap remains: with different base rates (11% vs 30%), equal TPR and equal FPR cannot both be reached. DPD stays high, and most of it is the base-rate difference, not model bias.
- **Race:** among the confident groups EOD drops from 0.081 to 0.063. Over all groups it rises, because the "Other" threshold rests on about 6 validation positives. Small groups must be flagged, not optimised.
- **Cost:** thresholds need the sensitive attribute at decision time (explicit disparate treatment). Reweighting avoids that.
- **Proxies:** the allowed features predict `sex` with AUC **0.932**, and `relationship` + `marital-status` alone reach **0.877** (`fairness.json`). Excluding `sex` therefore hides the attribute without removing it, so evaluation must still slice by it.

## Task 4: model card

[`model_card.md`](model_card.md), with the Adult model card as a section inside it.
