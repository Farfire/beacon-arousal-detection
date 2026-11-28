# 09 · Duration morphology rules after smoothing

**Date:** 2026-11-15 · **Branch:** [`experiment/2026-11-15-event-duration`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-15-event-duration)
**Result:** pooled development F1 0.7424 (hgb_smooth5_closing_opening3) · **Kaggle public F1:** not submitted
**Status:** Dropped (slightly below champion)

## What was tested
Apply a fixed 3-second minimum-duration morphology (opening, closing) to the champion's smoothed predictions.

## Method
Opening of 3 seconds: 0.7418. Closing plus opening of 3 seconds: 0.7424. Champion without it: 0.7433.

## Validation protocol
`configs/cv.json` (V1): 3 folds split by whole night, 60,000 uniformly sampled fit seconds per fold, one calibration night per fold for the cutoff, all 10 labelled nights validated exactly once (281,520 seconds), seed 42+fold, 2 CPU threads.

## Score and decision
F1 here is pooled over all validated seconds (never an average of fold scores). It is a development score on reused nights, not a hidden-test estimate. Status above is the decision recorded in the project registry.


## Scripts and results
- [branch experiment/2026-11-15-event-duration](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-15-event-duration)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
