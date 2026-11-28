# 13 · Alternate calibration-night pairs (V4)

**Date:** 2026-11-17 · **Branch:** [`experiment/2026-11-17-calibration-v4`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-17-calibration-v4)
**Result:** pooled development F1 0.7440 (pooled-two ensemble; protocol V4) · **Kaggle public F1:** not submitted
**Status:** Dropped (no robust benefit)

## What was tested
Check V3 with other calibration pairs and identical cutoff grids.

## Method
Pairs [8,7], [9,8], [9,7] with a matched 201-point cutoff grid. Multiscale HGB single 0.7421, pooled-two 0.7408. Ensemble single 0.7439, pooled-two 0.7440. No robust general benefit; some nights lose 0.05 to 0.07.

## Validation protocol
Separate `cv_calibration_v4`, 18 results.

## Score and decision
F1 here is pooled over all validated seconds (never an average of fold scores). It is a development score on reused nights, not a hidden-test estimate. Status above is the decision recorded in the project registry.


## Scripts and results
- [experiments/calibration_v4.py on branch](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-17-calibration-v4/experiments/calibration_v4.py)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
