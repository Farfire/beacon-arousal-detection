# 12 · Two calibration nights per fold (V3)

**Date:** 2026-11-16 · **Branch:** [`experiment/2026-11-16-calibration-v3`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-16-calibration-v3)
**Result:** pooled development F1 0.7685 (worst-two ensemble; protocol V3, not comparable with V1) · **Kaggle public F1:** not submitted
**Status:** Dropped (diagnostic, not promoted)

## What was tested
Test whether choosing the cutoff on two calibration nights instead of one is more stable.

## Method
First fit night moved to a second calibration night. Rerun RF72, contextual HGB, multiscale HGB, CatBoost depth 6 and the equal-weight ensemble. The apparent gain was confounded by the cutoff grid: a matching common grid lifts HGB from 0.7342 to 0.7554, two-night pooled gives 0.7631. Gains sit almost entirely in fold 1.

## Validation protocol
Separate `cv_calibration_v3` (fewer fit nights), 23 results, 12 fitted fold models.

## Score and decision
F1 here is pooled over all validated seconds (never an average of fold scores). It is a development score on reused nights, not a hidden-test estimate. Status above is the decision recorded in the project registry.

Lesson: a cutoff grid mismatch can look like a model improvement. Always compare on matched grids.

## Scripts and results
- [experiments/calibration_v3.py on branch](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-16-calibration-v3/experiments/calibration_v3.py)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
