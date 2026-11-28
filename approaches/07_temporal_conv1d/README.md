# 07 · Causal temporal Conv1D network

**Date:** 2026-11-14 · **Branch:** [`experiment/2026-11-14-temporal`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-14-temporal)
**Result:** pooled development F1 0.5228 (conv46_causal31_e12) · **Kaggle public F1:** not submitted
**Status:** Dropped (negative result)

## What was tested
A small neural temporal model over per-second features instead of hand-built context.

## Method
Causal 1-D network over a 31-second window (30 preceding seconds plus the current one) of 46 per-second inputs (40 signal features plus a 6-way expert stage one-hot): a pointwise layer, four dilated Conv1D layers (dilations 1, 2, 4, 8), AdamW, weighted binary cross-entropy. 12 epochs: 0.5228. 40 epochs: 0.4681, so longer training overfit.

## Validation protocol
`configs/cv.json` (V1): 3 folds split by whole night, 60,000 uniformly sampled fit seconds per fold, one calibration night per fold for the cutoff, all 10 labelled nights validated exactly once (281,520 seconds), seed 42+fold, 2 CPU threads.

## Score and decision
F1 here is pooled over all validated seconds (never an average of fold scores). It is a development score on reused nights, not a hidden-test estimate. Status above is the decision recorded in the project registry.


## Scripts and results
- [experiments/temporal_neural.py on branch](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-14-temporal/experiments/temporal_neural.py)
- [reports/temporal/REPORT.md on branch](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-14-temporal/reports/temporal/REPORT.md)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
