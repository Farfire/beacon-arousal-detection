# 06 · CatBoost on 72 features and context

**Date:** 2026-11-14 · **Branch:** [`experiment/2026-11-14-catboost`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-14-catboost)
**Result:** pooled development F1 0.6098 (catboost_offline_d6) · **Kaggle public F1:** not submitted
**Status:** Dropped

## What was tested
Replace HGB with CatBoost on the early feature sets.

## Method
Depth 6 and 7 CatBoost on offline and context features: offline d6 0.6098, context d6 0.5834, offline d7 0.5491.

## Validation protocol
`configs/cv.json` (V1): 3 folds split by whole night, 60,000 uniformly sampled fit seconds per fold, one calibration night per fold for the cutoff, all 10 labelled nights validated exactly once (281,520 seconds), seed 42+fold, 2 CPU threads.

## Score and decision
F1 here is pooled over all validated seconds (never an average of fold scores). It is a development score on reused nights, not a hidden-test estimate. Status above is the decision recorded in the project registry.


## Scripts and results
- [branch experiment/2026-11-14-catboost](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-14-catboost)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
