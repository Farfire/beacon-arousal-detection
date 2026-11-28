# 14 · Longer spectral windows and band-pass filtering

**Date:** 2026-11-18 · **Branch:** [`experiment/2026-11-18-spectral-windows`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-18-spectral-windows)
**Result:** pooled development F1 0.7542 (welch4_blend) · **Kaggle public F1:** not submitted
**Status:** Dropped (unpromoted lead)

## What was tested
Add relative band-power from longer or filtered windows to the 502 features.

## Method
Centered 4 s Hann spectrum 0.7294, 8 s Welch 0.7329, 0.5-45 Hz Butterworth then 4 s spectrum 0.7376; all below the control. The 4 s blend with CatBoost reached 0.7542 and improved all three folds, but night 8 lost 0.0665 F1, so it was not promoted.

## Validation protocol
`configs/cv.json` (V1): 3 folds split by whole night, 60,000 uniformly sampled fit seconds per fold, one calibration night per fold for the cutoff, all 10 labelled nights validated exactly once (281,520 seconds), seed 42+fold, 2 CPU threads. 21 planned fold fits, 11 results.

## Score and decision
F1 here is pooled over all validated seconds (never an average of fold scores). It is a development score on reused nights, not a hidden-test estimate. Status above is the decision recorded in the project registry.


## Scripts and results
- [experiments/spectral_windows.py on branch](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-18-spectral-windows/experiments/spectral_windows.py)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
