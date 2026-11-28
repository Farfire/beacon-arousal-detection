# 08 · Haar wavelet and spectral additions to the multiscale model

**Date:** 2026-11-15 · **Branch:** [`experiment/2026-11-15-wavelet-multiscale`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-15-wavelet-multiscale)
**Result:** pooled development F1 0.7279 (hgb_haar_context_smooth5) · **Kaggle public F1:** not submitted
**Status:** Dropped (below champion 0.7433)

## What was tested
Check whether wavelet features add to the multiscale champion.

## Method
Haar context 0.7279, Haar compact 0.7266, Haar plus spectral 0.7222. All below the champion.

## Validation protocol
`configs/cv.json` (V1): 3 folds split by whole night, 60,000 uniformly sampled fit seconds per fold, one calibration night per fold for the cutoff, all 10 labelled nights validated exactly once (281,520 seconds), seed 42+fold, 2 CPU threads.

## Score and decision
F1 here is pooled over all validated seconds (never an average of fold scores). It is a development score on reused nights, not a hidden-test estimate. Status above is the decision recorded in the project registry.


## Scripts and results
- [branch experiment/2026-11-15-wavelet-multiscale](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-15-wavelet-multiscale)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
