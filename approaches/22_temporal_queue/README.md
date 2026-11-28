# 22 · Temporal feature queue and DINOv2 candidate rescoring

**Date:** 2026-11-26 · **Branch:** [`experiment/2026-11-26-temporal-queue`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-26-temporal-queue)
**Result:** pooled development F1 0.7763 (offline_rich_three_seeds_blend25) · **Kaggle public F1:** not submitted
**Status:** Exploratory, not promoted

## What was tested
A streaming temporal model that keeps a queue of per-second features, plus a second-stage rescoring of candidate events with DINOv2 embeddings.

## Method
Each completed second is projected once; up to 62 s of hidden features are kept and a light temporal convolution estimates the arousal state. Three-seed blend: 0.7763 (two of three folds improve; short-event misses rose from 74 to 97). A short-event guard gave 0.7728 with all folds improving. DINOv2 on candidate windows gave 0.7525 against the frozen detector's 0.7558. An earlier 0.900 figure came from 320 balanced windows with event anchors and is not comparable with full-night scoring.

## Validation protocol
`configs/cv.json` (V1): 3 folds split by whole night, 60,000 uniformly sampled fit seconds per fold, one calibration night per fold for the cutoff, all 10 labelled nights validated exactly once (281,520 seconds), seed 42+fold, 2 CPU threads. Scored on all 281,520 seconds.

## Score and decision
F1 here is pooled over all validated seconds (never an average of fold scores). It is a development score on reused nights, not a hidden-test estimate. Status above is the decision recorded in the project registry.


## Scripts and results
- [experiments/queue_repeatability.py on branch](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-26-temporal-queue/experiments/queue_repeatability.py)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
