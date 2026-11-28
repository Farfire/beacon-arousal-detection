# 10 · Normalised CatBoost and HGB/CatBoost equal-weight ensemble

**Date:** 2026-11-15 · **Branch:** [`experiment/2026-11-15-normalized-catboost`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-15-normalized-catboost)
**Result:** pooled development F1 0.7473 (normalized_catboost_hgb_equalweight) · **Kaggle public F1:** 0.65459
**Status:** Dropped: better locally, worse on Kaggle

## What was tested
Apply CatBoost to the multiscale normalised features and blend with the HGB champion.

## Method
CatBoost depth 6: 0.7417, depth 8: 0.7274. Equal-weight average of HGB and CatBoost probabilities: 0.7473 (precision 0.8227, recall 0.6845), improving every local fold.

## Validation protocol
`configs/cv.json` (V1): 3 folds split by whole night, 60,000 uniformly sampled fit seconds per fold, one calibration night per fold for the cutoff, all 10 labelled nights validated exactly once (281,520 seconds), seed 42+fold, 2 CPU threads.

## Score and decision
F1 here is pooled over all validated seconds (never an average of fold scores). It is a development score on reused nights, not a hidden-test estimate. Status above is the decision recorded in the project registry.

Submitted 2026-11-15: public F1 0.65459, below the 0.74500 champion. The best public score stays 0.74500. No parameters were tuned against the public score afterwards; this shows that local gains of 0.004 do not guarantee a public gain.

## Scripts and results
- [branch experiment/2026-11-15-normalized-catboost](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-15-normalized-catboost)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
