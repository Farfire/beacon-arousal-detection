# 23 · Channel ablations, interactions and model fusion

**Date:** 2026-11-26 · **Branch:** [`experiment/2026-11-26-channel-montage`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-26-channel-montage)
**Result:** pooled development F1 0.7841 (queue_plus_unet_all) · **Kaggle public F1:** not submitted
**Status:** Exploratory, not promoted

## What was tested
Which channels matter, and does fusing the temporal queue with a U-Net help?

## Method
The queue plus U-Net fusion reaches 0.7841, only about 0.00009 above a cutoff-only change. Dropping the second EOG channel in the historical tree gives 0.7666 alone and all folds improve; fused with the strong queue it reaches 0.7791. Removing a channel also rebuilds grouped temporal summaries so it cannot leak back through them.

## Validation protocol
`configs/cv.json` (V1): 3 folds split by whole night, 60,000 uniformly sampled fit seconds per fold, one calibration night per fold for the cutoff, all 10 labelled nights validated exactly once (281,520 seconds), seed 42+fold, 2 CPU threads.

## Score and decision
F1 here is pooled over all validated seconds (never an average of fold scores). It is a development score on reused nights, not a hidden-test estimate. Status above is the decision recorded in the project registry.


## Scripts and results
- [experiments/channel_fusion.py on branch](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-26-channel-montage/experiments/channel_fusion.py)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
