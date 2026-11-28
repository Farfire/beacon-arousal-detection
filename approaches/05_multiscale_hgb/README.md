# 05 · Multiscale offline context HGB (public champion)

**Date:** 2026-11-14 · **Branch:** [`experiment/2026-11-14-multiscale`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-14-multiscale)
**Result:** pooled development F1 0.7433 (hgb_multiscale_combined_smooth5) · **Kaggle public F1:** 0.74500
**Status:** Kept: best verified Kaggle score

## What was tested
Large jump from adding multi-scale context and whole-night normalisation.

## Method
502 features per second: amplitude and band-power inputs, whole-night label-free robust normalisation, sleep stages, 5/15/30/60-second past and future context, HGB with 200 iterations, then fixed 5-second probability smoothing. Whole-night normalisation and future context make it an offline detector.

## Validation protocol
`configs/cv.json` (V1): 3 folds split by whole night, 60,000 uniformly sampled fit seconds per fold, one calibration night per fold for the cutoff, all 10 labelled nights validated exactly once (281,520 seconds), seed 42+fold, 2 CPU threads. Precision 0.8264, recall 0.6754.

## Score and decision
F1 here is pooled over all validated seconds (never an average of fold scores). It is a development score on reused nights, not a hidden-test estimate. Status above is the decision recorded in the project registry.

Submitted 2026-11-15: public F1 0.74500, rank 6 at the time (rank 15 when checked on 2026-11-25). This is the retained public champion. Local scores use reused development nights and are not an unbiased estimate of the hidden test score.

## Scripts and results
- [branch experiment/2026-11-14-multiscale](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-14-multiscale)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
