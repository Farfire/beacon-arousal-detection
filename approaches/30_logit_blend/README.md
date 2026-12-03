# 30. Fit-night-standardized logit blending with moderate-schedule temporal models

**Date:** 2026-12-03  
**Branch:** [`experiment/2026-12-03-logit-blend`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-12-03-logit-blend) (preregistration `3b302e6`, implementation `bdda404`, final `967a2e5`)  
**Status:** Dropped (negative result; not promoted, zero Kaggle submissions)

## What was tested
Whether fit-night-standardized logit blending (`0.5 * z_tilde_A + 0.5 * z_tilde_B`, with mean and standard deviation computed strictly on each fold's fit nights) with moderate-schedule class-weighted temporal models (12-epoch width-64 BiTCN and hidden-48 BiGRU, dropout 0.25, `pos_weight=neg/pos`) converts the previously observed tree+neural average-precision gain into thresholded F1 under unchanged V1.

## Validation protocol
Unchanged V1 (`configs/cv.json`, SHA-256 `9d5825f10315fc6dee6042eec354459c468b4706ac883f555a2a476ab05e0c15`): 3 whole-night folds, 60,000 uniformly sampled fit seconds per fold, single calibration night with shared 201-quantile grid and `>=` decision rule, CPU only, strictly 2 CPU threads.

## Score
- Matched V1 controls reproduced exact historical pooled F1: HGB `0.743295`, CatBoost `0.741658`, HGB+CatBoost champion `0.747288` (AP `0.846310`).
- Pure tree standardized logit blend `zlogit_hgb_catboost`: pooled F1 `0.746820` (AP `0.837675`).
- Prespecified primary `zlogit_blend_champ_bitcn`: pooled F1 **`0.696517`** (`-0.050771` vs champion, `-0.033896` vs matched `prob_blend_champ_bitcn` `0.730413`), AP `0.834509`, 3/10 nights improved.
- Secondary `prob_blend_champ_bigru`: pooled F1 `0.728808`, **AP `0.850551`** (`+0.004241` vs champion); `zlogit_blend_champ_bigru`: F1 `0.695663`, AP `0.840379`.

## Why it was dropped
Fit-night-standardized logit blending regressed every tested pair (including HGB+CatBoost) due to negative-tail vetoing in log-odds space under ~2.8% prevalence and in-sample fit-night vs. unseen-night dispersion shrinkage.

## Scripts and reports
- Scripts (on branch): `experiments/logit_blend.py`, `experiments/logit_blend_audit.py`
- Reports: [`PLAN.md`](../../reports/logit_blend/PLAN.md), [`RESULTS.md`](../../reports/logit_blend/RESULTS.md), [`audit.json`](../../reports/logit_blend/audit.json)
