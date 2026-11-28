# 15 · Spectral change contrasts versus the preceding 30 seconds

**Date:** 2026-11-20 · **Branch:** [`experiment/2026-11-20-spectral-contrasts`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-20-spectral-contrasts)
**Result:** pooled development F1 0.7558 (contrast_blend) · **Kaggle public F1:** not submitted
**Status:** Dropped (inconsistent across folds)

## What was tested
Feed the model the change in log band-power against the previous 30 seconds.

## Method
Three contrast variants (646 features) trail the champion standalone (0.7464, 0.7460, 0.7455). The CatBoost blend reached 0.7558 but two folds regressed (fold deltas +0.048, -0.066, -0.002) and nights 1 and 7 lost 0.15 and 0.09.

## Validation protocol
`configs/cv.json` (V1): 3 folds split by whole night, 60,000 uniformly sampled fit seconds per fold, one calibration night per fold for the cutoff, all 10 labelled nights validated exactly once (281,520 seconds), seed 42+fold, 2 CPU threads.

## Score and decision
F1 here is pooled over all validated seconds (never an average of fold scores). It is a development score on reused nights, not a hidden-test estimate. Status above is the decision recorded in the project registry.


## Scripts and results
- [experiments/spectral_contrasts.py on branch](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-20-spectral-contrasts)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
