# Approach 35: Zero-Recalibration Inference-Only Wake Masking and Exact-PR Thresholding on Frozen Candidate C

**Date:** 2026-12-17  
**Status:** Exploratory lead; not auto-promoted (Candidate C retained at `0.75953` public F1; zero Kaggle submissions)  
**Code branch:** [`experiment/2026-12-17-infer-wake-mask`](https://github.com/Farfire/beacon-arousal-detection/tree/f8d8f12079b554fb82aeba10457239ec3096931c) (preregistration `76bb74d`, implementation `c487fb5`, final `f8d8f12`)  
**Reports:** [PLAN.md](../../reports/infer_wake_mask/PLAN.md) · [RESULTS.md](../../reports/infer_wake_mask/RESULTS.md) · [summary.json](../../reports/infer_wake_mask/summary.json) · [audit.json](../../reports/infer_wake_mask/audit.json)

## What was tested
Six prespecified variants on the exact frozen 5-seed probability banks of neural-only Candidate C (Approach 31), with zero retraining and strictly **unmasked** calibration-only threshold selection:
1. `C_pointwise` (matched control, reproducing Candidate C to `0.00e+00` delta)
2. `C_infer_wake_mask` (**primary**: exact unmasked 201-quantile threshold identical to `C_pointwise`, plus inference-only `(score >= t*) & (stage != Wake)`)
3. `C_exact_pr_infer_wake_mask` (unmasked exact PR threshold + inference-only Wake mask)
4. `C_infer_wake_gap1` (unmasked 201-quantile threshold + inference-only Wake mask + non-Wake 1-second gap closure)
5. `C_exact_pr_plateau_infer_wake` (median of unmasked exact PR thresholds within `0.002` of calibration peak F1 + inference-only Wake mask)
6. `C_macro_cal_exact_pr_infer_wake` (mean of per-calibration-night exact PR thresholds + inference-only Wake mask)

## Validation protocol and scores
Evaluated on both `configs/cv.json` (V1, 3 folds) and `configs/lono_v1.json` (LONO, 10 folds) across all 281,520 labelled seconds:
- **Control `C_pointwise`:** V1 `0.72776` (AP `0.85182`) · LONO `0.78703` (AP `0.87830`)
- **Primary `C_infer_wake_mask`:** V1 **`0.73348`** (`+0.00571`, 6/10 improved, 4 tied, **0/10 regressed**) · LONO **`0.79443`** (`+0.00740`, **8/10 improved, 2 tied, 0/10 regressed**; night 3 flipped `-0.0653 -> +0.0052`)
- **Exact PR + inference Wake mask `C_exact_pr_infer_wake_mask`:** V1 **`0.74159`** (`+0.01383`, 7/0/3) · LONO **`0.79848`** (`+0.01145`, 6/0/4, worst night `-0.0040`)
- **Exact PR plateau + inference Wake mask `C_exact_pr_plateau_infer_wake`:** V1 **`0.74289`** (`+0.01513`, 7/1/2) · LONO **`0.79801`** (`+0.01098`, 5/0/5)

## Outcome
**Passed all preregistered consistency gates; retained as an exploratory lead (zero Kaggle submissions due to blocked live Kaggle access).** Keeping threshold calibration strictly unmasked eliminated Approach 34's LONO fold-3 threshold-shift artifact by construction, lifting LONO F1 by `+0.00740` (Precision `0.78738 -> 0.80232`, Recall unchanged `0.78668`, unmatched FA runs `190 -> 175`, overlap FP `741 -> 679`) with **0/10 regressed nights** on both V1 and LONO. Independent audit passed (`max_metric_diff = 0.00e+00`, 5/5 synthetic tests).

## Scripts
- `experiments/infer_wake_mask.py` (on branch `experiment/2026-12-17-infer-wake-mask`)
- `experiments/infer_wake_mask_audit.py` (on branch `experiment/2026-12-17-infer-wake-mask`)
