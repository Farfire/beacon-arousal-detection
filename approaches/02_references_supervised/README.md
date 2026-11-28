# 02 · Reference scores and supervised models (HGB, Random Forest, sleep stage and context)

**Date:** 2026-11-14 · **Branch:** `main`
**Result:** pooled development F1 0.5801 (hgb_enriched_stage_context) · **Kaggle public F1:** 0.60577
**Status:** Dropped (superseded by multiscale)

## What was tested
Establish the fixed V1 evaluation, reference scores and the first supervised family: 72-feature models, then amplitude, band-power, sleep-stage and temporal-context features.

## Method
Random-guess and all-positive references (all-positive F1 0.0546). RF and HistGradientBoosting (HGB) on 72 features: RF 0.1840, HGB 0.2128. Adding sleep stage gives HGB 0.3637. Adding stage plus temporal context gives 0.5801, the V1 winner of this first round; it was refitted on 60,000 seconds from nights 0-8, calibrated on night 9, and submitted.

## Validation protocol
`configs/cv.json` (V1): 3 folds split by whole night, 60,000 uniformly sampled fit seconds per fold, one calibration night per fold for the cutoff, all 10 labelled nights validated exactly once (281,520 seconds), seed 42+fold, 2 CPU threads.

## Score and decision
F1 here is pooled over all validated seconds (never an average of fold scores). It is a development score on reused nights, not a hidden-test estimate. Status above is the decision recorded in the project registry.

Independent audit of prediction coverage, labels, and pooled/fold/per-night metrics passed: see [EVALUATION_AUDIT.md](../../reports/EVALUATION_AUDIT.md).

## Scripts and results
- [experiments/references.py](../../experiments/references.py)
- [experiments/supervised.py](../../experiments/supervised.py)
- [experiments/train_selected.py](../../experiments/train_selected.py)
- [reports/supervised/](../../reports/supervised)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
