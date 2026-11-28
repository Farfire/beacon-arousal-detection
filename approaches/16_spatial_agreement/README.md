# 16 · Spatial EEG agreement (median and spread across channels)

**Date:** 2026-11-21 · **Branch:** [`experiment/2026-11-21-spatial-agreement`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-21-spatial-agreement)
**Result:** pooled development F1 0.7498 (spatial_context) · **Kaggle public F1:** not submitted
**Status:** Dropped (two folds regressed)

## What was tested
Median and spread across the eight EEG derivations to resist isolated-channel artefacts.

## Method
Standalone 0.7474, raw 0.7454, context 0.7498; CatBoost blends fell to 0.7301-0.7325. A separate branch (`experiment/2026-11-21-registry-preservation`) fixed a registry script that could overwrite champions without promotion gates; this is tooling, not a model.

## Validation protocol
`configs/cv.json` (V1): 3 folds split by whole night, 60,000 uniformly sampled fit seconds per fold, one calibration night per fold for the cutoff, all 10 labelled nights validated exactly once (281,520 seconds), seed 42+fold, 2 CPU threads.

## Score and decision
F1 here is pooled over all validated seconds (never an average of fold scores). It is a development score on reused nights, not a hidden-test estimate. Status above is the decision recorded in the project registry.


## Scripts and results
- [experiments/spatial_agreement.py on branch](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-21-spatial-agreement/experiments/spatial_agreement.py)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
