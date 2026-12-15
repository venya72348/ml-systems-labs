# Retraining trigger policy: Fashion-MNIST classifier (Lab 10)

**Model in production:** `models/baseline.onnx`, version = first 12 hex digits of its sha256 (`models/model_card.json`). Reference accuracy: 93.22% on the 10k test set.

## Signals

| Signal | Source | Computed by |
|---|---|---|
| **Input drift** | `logs/requests.jsonl` (per-request input mean, input std, 10-bin pixel histogram; no raw pixels) | `src/drift.py --check`: KS test (`scipy.stats.ks_2samp`) on per-image mean and std, PSI on the same two features and on the pixel histogram, all against 5,000 training images (`results/drift_reference.json`) |
| **Accuracy** | a labelled sample of recent production inputs (manual labelling, or delayed ground truth from users) | accuracy of the served model on that sample, compared with the reference accuracy |

A **drift alert** for a window of requests means: any KS p-value < **0.01**, or any PSI > **0.2**.

## Trigger rule

Retrain when **either** of these holds:

1. **A drift alert on 3 consecutive days.** One check per calendar day (UTC) over that day's requests, with at least 50 requests per day. A single alerting day is logged but does not trigger retraining, because one batch of unusual clients should not cause a model change.
2. **Accuracy drop > 5 percentage points** (absolute) on the labelled sample. This triggers immediately, with or without a drift alert, because concept drift (same inputs, new labels) is invisible to input-drift tests.

Both rules are implemented in `drift.retrain_decision()` and covered by `tests/test_drift.py`.

## What happens on a trigger

1. Freeze a snapshot of the recent requests that caused the alert. The log holds hashes and summaries only, so the raw inputs must be collected through a separate, consented channel.
2. Find the cause first. A **pipeline bug** (for example, a client that stopped normalising, or inverted images) is fixed at the client and is **not** retrained on. A **real shift** (new product photos, new camera) needs new labelled data.
3. Retrain with the Lab 7 recipe on the old training data plus the new labelled data. Evaluate on the old test set **and** on the new labelled sample.
4. Release only if the regression test passes (≥ 93.22% − 2 pp on the fixed 1000 images) and the new sample is not worse. Export a new ONNX file, which gets a new sha256 and version, and update the model card. Keep the previous file for rollback.
5. Rebuild the drift reference from the new training set.

## Demonstration

`python lab10/src/drift.py --simulate` sends clean and shifted inputs through the API. `results/drift_alerts.log` and `results/drift_table.csv` show which shifts raise an alert and how much accuracy each one costs (see README, task 6).
