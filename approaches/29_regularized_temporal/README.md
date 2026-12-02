# Regularized BiTCN with calibration-only temperature scaling

**Date:** 2026-12-02. **Status:** Dropped; no promotion. **Branch:** [`experiment/2026-12-02-regularized-temporal`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-12-02-regularized-temporal), commit [`e372753`](https://github.com/Farfire/beacon-arousal-detection/commit/e372753aa0dc24ae3cd526d388e7698a21beac12).

## What was tested

Under unchanged V1 `configs/cv.json`, a 502-feature BiTCN used width 32, dropout 0.35, 7 epochs, and unweighted `BCEWithLogitsLoss`. Per-timestep `LayerNorm`, 512-second masked training chunks, 64-second halos, the exact 60,000 sampled fit targets, and offline per-night label-free normalization/context were retained. Temperature `T` was optimized by calibration-night binary log loss, then the shared 201-quantile calibration grid and `>=` rule selected the cutoff. The primary candidate averaged its temperature-scaled scores 0.5/0.5 with the frozen local HGB/CatBoost champion.

## Result

The primary blend scored pooled F1 **0.740371**, precision **0.690354**, recall **0.798202**, and AP **0.830604** across all 281,520 validation seconds. The matched local champion scored F1 **0.747288**, precision **0.822733**, recall **0.684517**, AP **0.846310**. Candidate F1 improved on 6/10 nights and fold 0, but regressed folds 1 and 2, including night 1 by `-0.224278` F1; this is not a robust gain. Standalone BiTCN F1 was `0.653825` before and after temperature scaling.

## Validation and artifacts

The independent audit verified all V1 validation rows, labels, calibration cutoffs, sample-index hashes, finite scores, binary decisions, and fold/night metrics. The three matched controls reproduced their historical V1 scores exactly. No fit warnings occurred. Full predictions, score banks, and checkpoints stay local and git-ignored; scripts, aggregate metrics, plan, report, and audit are on the experiment branch. No Kaggle submission was made.

- [Plan](../../reports/regularized_temporal/PLAN.md)
- [Results](../../reports/regularized_temporal/RESULTS.md)
- [Audit](../../reports/regularized_temporal/audit.json)
- Scripts on branch: `experiments/regularized_temporal.py`, `experiments/regularized_temporal_audit.py`
