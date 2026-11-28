# 03 · Wavelet and spectral context features

**Date:** 2026-11-14 · **Branch:** `main`
**Result:** pooled development F1 0.5427 (hgb_combined_smooth5_context) · **Kaggle public F1:** not submitted
**Status:** Dropped

## What was tested
Test whether wavelet energy, spectral band features and temporal smoothing beat the stage-context model.

## Method
Four HGB variants: wavelet context 0.4457, spectral context 0.2818, combined context 0.5253, combined plus 5-second probability smoothing 0.5427. All stayed below the stage-context model (0.5801).

## Validation protocol
`configs/cv.json` (V1): 3 folds split by whole night, 60,000 uniformly sampled fit seconds per fold, one calibration night per fold for the cutoff, all 10 labelled nights validated exactly once (281,520 seconds), seed 42+fold, 2 CPU threads.

## Score and decision
F1 here is pooled over all validated seconds (never an average of fold scores). It is a development score on reused nights, not a hidden-test estimate. Status above is the decision recorded in the project registry.


## Scripts and results
- [experiments/wavelet_context.py](../../experiments/wavelet_context.py)
- [reports/wavelet_context/](../../reports/wavelet_context)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
