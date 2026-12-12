# 31 · Full-night neural ensemble (BiGRU + temporal CNN + 1D U-Net) with the tree champion

**Date:** 2026-12-11/12 · **Branch:** [`experiment/2026-12-11-fullnight-neural`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-12-11-fullnight-neural)
**Result:** primary `champion_plus_neural_equal_rankgauss` V1 F1 **0.7684** (matched champion 0.7473), LONO F1 **0.7852** (matched 0.7509) · **Kaggle public F1:** 0.75953 for the neural-only candidate C (0.72714 for the primary tree blend)
**Status:** Neural-only C is the public reference. Local development comparisons remain exploratory.

## What was tested
A friend's recipe: second-by-second segmentation over whole nights, per-night normalized physiological features, GRU + CNN + U-Net probability averaging, an F1-maximizing threshold, and leave-one-night-out validation.

## Method
Inputs: 120 per-second `enriched_v1` channel features + 6 expert-stage one-hots. Four normalizations compared (fit-night scaler, per-night robust, z-score, rank-Gauss); rank-Gauss chosen by a preregistered calibration-only rule. BiGRU, dilated temporal CNN and 4-level 1D U-Net with per-timestep LayerNorm, AdamW, 32 epochs, checkpoints 4/8/16/32, 2 seeds; grid over context length (256/1024/2048 s), class weighting (none or √(neg/pos)) and dropout (0.1/0.3). Configuration and epoch chosen per fold on calibration F1; equal-weight neural average; 0.5/0.5 with the HGB+CatBoost champion.

## Validation protocol
Two protocols, reported separately: unchanged V1 (`configs/cv.json`; neural loss on the exact 60,000 V1 fit seconds) and new LONO v1 (`configs/lono_v1.json`; each night held out once, 7 fit + 2 calibration nights, neural loss on every fit second). Thresholds, configurations, normalization and weights chosen on calibration nights only. Matched tree champion rerun under both (V1 reproduced exactly).

## Score and decision
Primary beats the matched champion under both protocols: V1 +0.021 pooled F1 (6/10 nights), LONO +0.034 (7/10 nights); AP 0.882 / 0.887 vs 0.846 / 0.828. Gains come from fewer false alarms; short (≤5 s) events are still missed. Details: [RESULTS](../../reports/fullnight_neural/RESULTS.md). Fabian uploaded the final-fit candidates (fit nights 0–7, calibration 8–9). C scored 0.75953, ahead of standalone HGB (0.74500) and all four tested tree blends. See the [public comparison](../../reports/fullnight_neural/RESULTS.md#public-kaggle-results-for-candidates-b-c-d-and-f).

Paired A100 follow-up recovered short events at the cost of more false alarms. It failed the preregistered checks and was dropped. Fixed-seed 64-epoch neural-only replay improved V1 and reduced LONO F1. [Matched follow-ups](../../reports/fullnight_neural/RESULTS.md#short-event-weighting-and-matched-neural-only-replays).

The standalone temporal CNN missed fewer short events (75 versus C's 85 under LONO) while producing 127 more false-alarm runs. The rule-based short-event gates preserved C's original detections and did not improve pooled F1. [Replay results](../../reports/fullnight_neural/RESULTS.md#individual-architectures-and-short-event-routing).

## Scripts and results
- `experiments/fullnight_common.py`, `fullnight_neural.py`, `fullnight_trees.py`, `fullnight_analyze.py`, `fullnight_events.py`, `fullnight_pick_norm.py`, `fullnight_final.py` (on branch)
- [Plan](../../reports/fullnight_neural/PLAN.md) · [Results](../../reports/fullnight_neural/RESULTS.md) · [summary.json](../../reports/fullnight_neural/summary.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
