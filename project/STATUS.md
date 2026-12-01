# Individual project: status

**Bilingual, Dialect-Robust On-device Keyword Spotting (English + Ukrainian)**
Veniamin Vyrovyi, ID 72348. Proposal: [`lab06/PROPOSAL.md`](../lab06/PROPOSAL.md)

_Last updated: 2026-12-01_

## Done

- Proposal written (Lab 6): problem, datasets, 22-class bilingual setup, success metrics,
  deployment constraints (latency ≤ 50 ms CPU incl. features, size ≤ 5 MB), risks.
- English pipeline implemented (`project/`):
  - `configs/kws.yaml`: reproducible config (seed, data, features, augmentation, model, training, latency).
  - `src/data_pipeline.py`: downloads Google Speech Commands v2, builds speaker-safe splits,
    "unknown" subsampling, "silence" from background noise with leak-free 80/10/10 time split.
  - `src/train.py`: DS-CNN baseline, log-mel features computed inside the model (counted in latency),
    AdamW + cosine, early stopping, AMP, CPU latency measurement.
- Ukrainian data exploration script: `src/ua_explore.py` (word and speaker counts from MSWC metadata,
  Common Voice accent-label coverage).

## In progress

- English FP32 baseline training (12 classes). Results will be in `results/metrics.json`.
- Choosing the 10 Ukrainian command words by clip and speaker count (`results/ua_word_counts.csv`).

## Change to the proposal: dialect test set

Instead of own recordings, the dialect/accent test set will be built from **Common Voice accent labels**
(MSWC clips are cut from Common Voice, so every keyword clip can be linked to its speaker's
self-reported accent). Groups follow the proposal (Northern, South-Western, South-Eastern, Surzhyk,
Ukrainian-accented English). If some group has too few speakers it is merged or reported as
low-confidence; if labels are too sparse overall, robustness is measured on speaker variation plus
speed/pitch/noise perturbations instead.

## Next steps

1. Finish English baseline: accuracy, size, latency vs. constraints.
2. Fix the 10 Ukrainian words, build the Ukrainian MSWC subset, extend the model to 22 classes.
3. Build the accent/dialect test set from Common Voice metadata.
4. int8 post-training quantization; per-language and per-group accuracy before/after.
5. Report with the compression-fairness analysis.
