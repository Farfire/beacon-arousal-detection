# Results: Bounded Temporal Neural Models on Multiscale V1 Features

**Date:** 2026-12-01  
**Branch:** `experiment/2026-12-01-temporal-multiscale`  
**Preregistration commit:** `74585d0189a10a3815b750f8619287bc17a3ed10` (pre-training LayerNorm fix commit: `58e2eae148be895e4f1c3fa75ec228a6ba39e25e`)  
**Protocol:** Unchanged V1 (`configs/cv.json`, SHA-256 `9d5825f10315fc6dee6042eec354459c468b4706ac883f555a2a476ab05e0c15`), 2 CPU threads, CPU only, 0 fit warnings.  
**Decision:** **No promotion, ZERO Kaggle submissions.** Primary candidate `blend_champ_bitcn502` scored pooled F1 `0.735338` (`-0.011950` vs local champion `0.747288`, `-0.007957` vs public champion `0.743295`). Live Kaggle verification was also blocked behind the Mac lock screen.

## 1. Pooled and Per-Fold Metrics (All 281,520 Validated Seconds)

All scores are exploratory development scores on the reused 10 V1 nights, not untouched test estimates. Average precision (AP) measures threshold-free ranking quality (area under the precision–recall curve).

| Candidate | Params | Pooled F1 | Precision | Recall | AP | Fold F1 `[0, 1, 2]` | Cal Thresholds `[0, 1, 2]` | Runtime (s) |
|---|---:|---:|---:|---:|---:|---|---|---:|
| `control_hgb_multiscale_smooth5` | — | **0.743295** | 0.826363 | 0.675402 | 0.841044 | `[0.7231, 0.7554, 0.7651]` | `[0.5848, 0.5749, 0.5621]` | 51.8 |
| `control_catboost_depth6` | — | **0.741658** | 0.715682 | 0.769591 | 0.842440 | `[0.7535, 0.6759, 0.7671]` | `[0.5246, 0.3436, 0.5756]` | 115.5 |
| `control_ensemble_hgb_catboost` | — | **0.747288** | 0.822733 | 0.684517 | 0.846310 | `[0.7246, 0.7587, 0.7730]` | `[0.6138, 0.5774, 0.5634]` | 1.9 |
| `bitcn_multiscale_502` | 197,761 | 0.692182 | 0.665382 | 0.721231 | 0.794594 | `[0.6626, 0.6770, 0.7315]` | `[0.9818, 0.0236, 0.1779]` | 552.0 |
| `bitcn_multiscale_382_norm` | 190,081 | 0.699363 | 0.654385 | 0.750981 | 0.793465 | `[0.6865, 0.6870, 0.7188]` | `[0.9627, 0.0952, 0.0120]` | 480.5 |
| `bigru_multiscale_502` | 107,297 | 0.647261 | 0.608652 | 0.691100 | 0.766167 | `[0.6215, 0.6961, 0.6495]` | `[0.9828, 0.2468, 0.5951]` | 478.0 |
| `blend_hgb_bitcn502` | — | 0.720126 | 0.748872 | 0.693506 | 0.848289 | `[0.6907, 0.6764, 0.7867]` | `[0.7355, 0.1872, 0.6965]` | 1.9 |
| `blend_hgb_bitcn382` | — | 0.721763 | 0.698791 | 0.746297 | 0.847000 | `[0.6975, 0.6923, 0.7633]` | `[0.7097, 0.2281, 0.2003]` | 1.9 |
| `blend_hgb_bigru502` | — | 0.688008 | 0.646934 | 0.734650 | 0.850087 | `[0.6924, 0.7062, 0.6762]` | `[0.7543, 0.2907, 0.4235]` | 1.9 |
| `blend_champ_bitcn502` *(primary)* | — | **0.735338** | 0.721971 | 0.749209 | 0.849603 | `[0.7218, 0.6811, 0.7902]` | `[0.6283, 0.1919, 0.6941]` | 1.9 |
| `blend_champ_bigru502` | — | 0.689573 | 0.649017 | 0.735536 | **0.851835** | `[0.6937, 0.7075, 0.6781]` | `[0.7717, 0.2986, 0.4384]` | 1.9 |

## 2. Per-Night F1 Breakdown (Primary Blend vs Controls)

| Night | Fold | HGB Control | Ensemble Control | `bitcn_382_norm` | `blend_champ_bitcn502` | Delta vs Ensemble |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0.7398 | 0.7431 | 0.7600 | 0.7659 | +0.0228 |
| 1 | 1 | 0.8341 | 0.8344 | 0.6243 | 0.6742 | **-0.1601** |
| 2 | 2 | 0.6548 | 0.6617 | 0.7240 | 0.7013 | +0.0396 |
| 3 | 0 | 0.6374 | 0.6576 | 0.6744 | 0.7258 | +0.0682 |
| 4 | 1 | 0.6294 | 0.6370 | 0.6562 | 0.6396 | +0.0026 |
| 5 | 2 | 0.8295 | 0.8373 | 0.7304 | 0.8488 | +0.0115 |
| 6 | 0 | 0.7397 | 0.7303 | 0.5431 | 0.6305 | **-0.0998** |
| 7 | 1 | 0.8158 | 0.8202 | 0.7718 | 0.7337 | **-0.0865** |
| 8 | 2 | 0.8203 | 0.8293 | 0.7012 | 0.8290 | -0.0003 |
| 9 | 0 | 0.7474 | 0.7465 | 0.7446 | 0.7724 | +0.0260 |

Six of ten nights improved on `blend_champ_bitcn502`, and fold 2 reached `0.7902` (`+0.0172`), but severe calibration-driven regressions on nights 1 (`-0.1601`), 6 (`-0.0998`), and 7 (`-0.0865`) pulled pooled F1 below both controls.

## 3. Key Findings and Failure Mechanism

1. **H1 confirmed (neural recovery):** Moving from causal 46-feature Conv1D (`0.5228`) to non-causal per-night normalized multiscale sequence models raised standalone neural pooled F1 by **+0.1766** (`bitcn_multiscale_382_norm`: `0.6994`, `bitcn_multiscale_502`: `0.6922`, `bigru_multiscale_502`: `0.6473`).
2. **H2 confirmed (normalized-only input):** Removing the 120 raw unnormalized columns improved standalone BiTCN pooled F1 from `0.6922` to `0.6994` (`+0.0072`).
3. **H3 rejected at thresholded F1, but positive at ranking (AP):** Every fixed tree+neural blend **exceeded the local champion's average precision** (`0.846310` → up to `0.851835` for `blend_champ_bigru502` and `0.849603` for `blend_champ_bitcn502`), showing genuine complementary ranking signal.
4. **Root cause of thresholded F1 loss — severe 25-epoch overfitting and probability saturation:** Training loss collapsed from `~0.50–0.77` to `0.025–0.051` across the 5–6 fit nights under `pos_weight ≈ 35`. This pushed neural probabilities toward `0` and `1`, causing extreme fold-to-fold calibration threshold swings (`0.012` to `0.983`, vs `0.563–0.614` for the tree ensemble) and destabilizing single-night threshold transfer.

## 4. Audit Verification

Independent audit (`experiments/temporal_multiscale_audit.py` → `reports/temporal_multiscale/audit.json`) **passed** with zero warnings:
- All 3 matched V1 controls reproduced historical pooled F1 with `0.0` float difference (`0.743295`, `0.741658`, `0.747288`).
- All 11 prediction CSVs verified across all `281,520` seconds (`7,899` positive seconds), exact raw labels, fold assignments, calibration-only 201-quantile thresholds, `>=` binary decisions, and pooled/fold/per-night F1, precision, recall, and AP.
- All 6 fixed equal-weight blends verified against component score banks (`max_abs_diff <= 1e-12`).
- Synthetic invariants passed: unmasked labels produce `0.0` loss difference; BiTCN chunked forward pass (`HALO=64 >= 60`) matches full-sequence inference with `0.0` max absolute difference.

## 5. Next Hypothesis (Proposed, Not Tested)

To convert the measured `+0.0033` to `+0.0055` AP ranking gain into thresholded F1 without probability saturation: preregister a strongly regularized, shorter-schedule BiTCN/BiGRU (`6–8` epochs, smaller hidden width `32`, higher dropout `0.35`, label smoothing or focal/unweighted BCE without `pos_weight ≈ 35`, and **temperature-scaled or standardized logit-space blending** calibrated strictly on calibration nights). Do not tune epochs or weights on validation nights.
