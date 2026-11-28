# 25 · Nested search recovery

**Date:** 2026-11-27 · **Branch:** [`experiment/2026-11-27-research-recovery`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-27-research-recovery)
**Result:** pooled development F1 0.7738 (nested_queue_25pct) · **Kaggle public F1:** not submitted
**Status:** Exploratory, not promoted

## What was tested
Finish an interrupted nested search with an audited protocol.

## Method
96 completed search cells (144 inherited and 144 new inner fits), 12 final fits, 14 audited results. Primary pooled F1 0.7738 (precision 0.8691, recall 0.6974). It beats the historical local champion on nine nights but loses 0.0102 to the frozen temporal reference (0.7841) and loses on seven nights. Nested selection adds a fit-night label and compute budget, so it is not directly comparable.

## Validation protocol
`configs/cv.json` (V1): 3 folds split by whole night, 60,000 uniformly sampled fit seconds per fold, one calibration night per fold for the cutoff, all 10 labelled nights validated exactly once (281,520 seconds), seed 42+fold, 2 CPU threads. Plus nested selection on fit nights.

## Score and decision
F1 here is pooled over all validated seconds (never an average of fold scores). It is a development score on reused nights, not a hidden-test estimate. Status above is the decision recorded in the project registry.


## Scripts and results
- [experiments/recovery_finish.py on branch](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-27-research-recovery/experiments/recovery_finish.py)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
