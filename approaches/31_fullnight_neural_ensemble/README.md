# 31 · Full-night neural ensemble (BiGRU + temporal CNN + 1D U-Net) with the tree champion

**Date:** 2026-12-11/12 · **Branch:** [`experiment/2026-12-11-fullnight-neural`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-12-11-fullnight-neural)
**Result:** primary `champion_plus_neural_equal_rankgauss` V1 F1 **0.7684** (matched champion 0.7473), LONO F1 **0.7852** (matched 0.7509). Neural-only candidate C scored **0.75953** on Kaggle public; the uploaded tree+neural candidate A scored **0.72714**.
**Status:** Exploratory; candidate C is the current verified public best, while the primary local blend did not transfer to a higher public score.

## What was tested
A friend's recipe: second-by-second segmentation over whole nights, per-night normalized physiological features, GRU + CNN + U-Net probability averaging, an F1-maximizing threshold, and leave-one-night-out validation.

## Method
Inputs: 120 per-second `enriched_v1` channel features + 6 expert-stage one-hots. Four normalizations compared (fit-night scaler, per-night robust, z-score, rank-Gauss); rank-Gauss chosen by a preregistered calibration-only rule. BiGRU, dilated temporal CNN and 4-level 1D U-Net with per-timestep LayerNorm, AdamW, 32 epochs, checkpoints 4/8/16/32, 2 seeds; grid over context length (256/1024/2048 s), class weighting (none or √(neg/pos)) and dropout (0.1/0.3). Configuration and epoch chosen per fold on calibration F1; equal-weight neural average; 0.5/0.5 with the HGB+CatBoost champion.

## Validation protocol
Two protocols, reported separately: unchanged V1 (`configs/cv.json`; neural loss on the exact 60,000 V1 fit seconds) and new LONO v1 (`configs/lono_v1.json`; each night held out once, 7 fit + 2 calibration nights, neural loss on every fit second). Thresholds, configurations, normalization and weights chosen on calibration nights only. Matched tree champion rerun under both (V1 reproduced exactly).

## Score and decision
Primary beats the matched champion under both protocols: V1 +0.021 pooled F1 (6/10 nights), LONO +0.034 (7/10 nights); AP 0.882 / 0.887 vs 0.846 / 0.828. Gains come from fewer false alarms; short (≤5 s) events are still missed. Details: [RESULTS](../../reports/fullnight_neural/RESULTS.md). Public submissions show neural-only candidate C at 0.75953, above HGB's 0.74500; the tree+neural primary candidate A scored 0.72714.

## Scripts and results
- `experiments/fullnight_common.py`, `fullnight_neural.py`, `fullnight_trees.py`, `fullnight_analyze.py`, `fullnight_events.py`, `fullnight_pick_norm.py`, `fullnight_final.py` (on branch)
- [Plan](../../reports/fullnight_neural/PLAN.md) · [Results](../../reports/fullnight_neural/RESULTS.md) · [summary.json](../../reports/fullnight_neural/summary.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
