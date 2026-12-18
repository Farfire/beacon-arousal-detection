# Approach 36 Results — Calibration-Only Neural Score Fusion, Multi-Checkpoint Ensembling & Light Temporal Smoothing

**Date:** 2026-12-18  
**Branch:** `experiment/2026-12-18-neural-score-fusion`  
**Preregistration commit:** `4be21b046e9e57c1a714d662659a806d93ef5395`  
**Implementation commit:** `84f8e72cafcb8f315c083ada451cc18ee2147693`  
**Runtime:** `17.234 s` (evaluation) + `2.537 s` (independent audit), strictly 2 CPU threads, 0 warnings, 0 retraining.  
**Decision:** **Primary gate failed; no promotion and ZERO Kaggle submissions.** Live Kaggle verification remains blocked (`kaggle` CLI absent, `~/.kaggle/` absent, leaderboard HTTP 404, submissions API HTTP 401).

## 1. Headline Results (Exploratory Development Scores, 281,520 Seconds)

All variants were evaluated on the exact frozen 5-seed Candidate C neural probability banks (`followup/neural/`) under both unchanged V1 (`configs/cv.json`) and LONO (`configs/lono_v1.json`). Both matched controls (`C_pointwise` and `C_infer_wake_mask`) reproduced Approach 35 to `0.00e+00` delta.

### V1 (`configs/cv.json`, 3 folds, 1 calibration night/fold)

| Variant | Pooled F1 | $\Delta$ vs `C_infer_wake` | Nights (+/=/−) | Worst Night $\Delta$ | Precision | Recall | AP | Short Miss (≤5 s) | FA Runs | Overlap FP s |
|---|---:|---:|:---:|---:|---:|---:|---:|:---:|---:|---:|
| `C_pointwise` (control) | 0.72776 | -0.00571 | 0/4/6 | -0.0304 | 0.75996 | 0.69819 | 0.85182 | 83/190 | 253 | 640 |
| `C_infer_wake_mask` (control) | 0.73348 | +0.00000 | 0/10/0 | +0.0000 | 0.77252 | 0.69819 | 0.85756 | 83/190 | 240 | 584 |
| **`C_temp_scaled_infer_wake` (primary)** | **0.73144** | **-0.00204** | **4/0/6** | **-0.0092** | **0.77392** | **0.69338** | **0.85700** | **82/190** | **229** | **576** |
| `C_logit_mean_infer_wake` | 0.73508 | +0.00160 | 6/0/4 | -0.0094 | 0.77205 | 0.70148 | 0.85800 | 83/190 | 240 | 590 |
| `C_smooth3_infer_wake` | 0.73703 | +0.00356 | 7/0/3 | -0.0033 | 0.77638 | 0.70148 | 0.85831 | 89/190 | 184 | 627 |
| `C_smooth5_infer_wake` | 0.75074 | +0.01727 | 7/0/3 | -0.0053 | 0.82875 | 0.68616 | 0.85642 | 99/190 | 121 | 480 |
| `C_ckpt_e16_e32_infer_wake` | 0.73688 | +0.00341 | 7/0/3 | -0.0044 | 0.77497 | 0.70237 | 0.85584 | 85/190 | 231 | 582 |
| `C_temp_smooth3_infer_wake` | 0.73517 | +0.00169 | 4/0/6 | -0.0059 | 0.77550 | 0.69882 | 0.85792 | 90/190 | 187 | 623 |
| `C_temp_scaled_exact_pr_infer_wake` | 0.73945 | +0.00597 | 4/1/5 | -0.0056 | 0.79108 | 0.69414 | 0.85700 | 86/190 | 196 | 560 |

### LONO (`configs/lono_v1.json`, 10 folds, 2 calibration nights/fold)

| Variant | Pooled F1 | $\Delta$ vs `C_infer_wake` | Nights (+/=/−) | Worst Night $\Delta$ | Precision | Recall | AP | Short Miss (≤5 s) | FA Runs | Overlap FP s |
|---|---:|---:|:---:|---:|---:|---:|---:|:---:|---:|---:|
| `C_pointwise` (control) | 0.78703 | -0.00740 | 0/2/8 | -0.0452 | 0.78738 | 0.78668 | 0.87830 | 85/190 | 190 | 741 |
| `C_infer_wake_mask` (control) | 0.79443 | +0.00000 | 0/10/0 | +0.0000 | 0.80232 | 0.78668 | 0.88379 | 85/190 | 175 | 679 |
| **`C_temp_scaled_infer_wake` (primary)** | **0.79336** | **-0.00106** | **2/1/7** | **-0.0041** | **0.80319** | **0.78377** | **0.88901** | **85/190** | **168** | **670** |
| `C_logit_mean_infer_wake` | 0.78363 | -0.01080 | 3/0/7 | -0.0738 | 0.76911 | 0.79871 | 0.88714 | 80/190 | 200 | 824 |
| `C_smooth3_infer_wake` | 0.79475 | +0.00032 | 5/1/4 | -0.0606 | 0.79636 | 0.79314 | 0.88343 | 90/190 | 155 | 735 |
| `C_smooth5_infer_wake` | 0.79270 | -0.00173 | 5/0/5 | -0.0641 | 0.79907 | 0.78643 | 0.88094 | 97/190 | 141 | 759 |
| `C_ckpt_e16_e32_infer_wake` | 0.79156 | -0.00287 | 3/0/7 | -0.0582 | 0.79766 | 0.78554 | 0.88411 | 89/190 | 169 | 703 |
| `C_temp_smooth3_infer_wake` | 0.79647 | +0.00204 | 6/0/4 | -0.0060 | 0.80491 | 0.78820 | 0.88825 | 88/190 | 152 | 686 |
| `C_temp_scaled_exact_pr_infer_wake` | 0.79628 | +0.00185 | 2/1/7 | -0.0212 | 0.79613 | 0.79643 | 0.88901 | 86/190 | 173 | 718 |

## 2. Diagnostic Findings

1. **Systematic architecture miscalibration polarity across all 13 folds:** Calibration-only NLL temperature fitting revealed a consistent miscalibration hierarchy across every V1 and LONO fold:
   - **TCN** is systematically overconfident ($T_{\text{tcn}} \in [1.118, 1.928]$, LONO mean `1.62`, V1 mean `1.45`).
   - **BiGRU** is mildly overconfident ($T_{\text{gru}} \in [0.992, 1.283]$, LONO mean `1.13`, V1 mean `1.13`).
   - **1D U-Net** is systematically underconfident ($T_{\text{unet}} \in [0.658, 0.903]$, LONO mean `0.83`, V1 mean `0.71`).
2. **Ranking AP gain vs. thresholded F1:** Aligning per-architecture temperatures lifted LONO threshold-free Average Precision by **`+0.00522`** (`0.88379 -> 0.88901`, the highest AP recorded on Candidate C), cut FA runs (`175 -> 168`) and overlap FPs (`679 -> 670`) with unchanged short misses (`85/190`). However, under the 201-quantile grid, `C_temp_scaled_infer_wake` slightly trailed `C_infer_wake_mask` on pooled F1 (`-0.00204` V1, `-0.00106` LONO, 2/1/7 nights), failing the preregistered primary gate. Even with exact PR (`0.79628` LONO), it stayed below Approach 35's `C_exact_pr_infer_wake_mask` (`0.79848` LONO).
3. **Temperature scaling stabilizes night-6 threshold jumps when combined with light smoothing:** Uncalibrated `C_smooth3_infer_wake`, `C_smooth5_infer_wake`, and `C_ckpt_e16_e32_infer_wake` all suffered a `-0.058` to `-0.064` threshold-jump regression on LONO night 6. Pairing temperature scaling with 3 s triangular smoothing (`C_temp_smooth3_infer_wake`) eliminated that night-6 crash (worst night `-0.0060`, night 5) and reached **`0.79647` LONO** (`+0.00204` vs `C_infer_wake_mask`, 6/0/4 nights, FA runs `175 -> 152`), but the gain is small and trades `+3` short-event misses (`85 -> 88/190`).
4. **Log-odds fusion (`C_logit_mean_infer_wake`) confirms Kittler et al. (1998):** Despite raising LONO AP (`+0.00335`) and cutting short misses (`85 -> 80/190`), raw logit averaging regressed LONO F1 (`0.78363`, `-0.01080`, night 3 `-0.0738`) due to tail sensitivity.
5. **Temporal smoothing alone trades short-arousal recall for FA reduction:** 3 s and 5 s kernels sharply cut FA runs (`175 -> 155 -> 141` LONO; `240 -> 184 -> 121` V1) and lifted V1 F1 (`0.75074` for 5 s), but blurred ≤5 s arousals (`85 -> 90 -> 97` LONO misses; `83 -> 89 -> 99` V1 misses).

## 3. Audit & Limitations

- Independent audit (`reports/neural_score_fusion/audit.json`) **PASSED** across all 18 prediction CSVs (281,520 rows each), raw targets, fold assignments, SHA-256 hashes, exact `0.00e+00` control reproduction vs Approach 35, exact `0.00e+00` metric recomputation, calibration NLL monotonicity, zero Wake predictions on masked variants, and 5/5 synthetic unit tests.
- All 10 nights have been reused across development iterations; scores are exploratory development scores, not untouched test estimates.
- HubIA DGX SSH authentication (`Permission denied`) blocked GPU training this run, and live Kaggle verification remains blocked.

## 4. Next Hypothesis (Untested)

- Pause further score-space postprocessing on frozen Candidate C probabilities (`C_infer_wake_mask` at `0.79443` LONO with 0/10 regressed nights and `C_exact_pr_infer_wake_mask` at `0.79848` remain the cleanest leads).
- Once HubIA DGX SSH access is restored, train new neural models on `enriched_v1` with **BCE + Soft-Dice loss** (and/or architecture-specific `pos_weight` tuning informed by TCN's overconfidence vs U-Net's underconfidence) to directly sharpen arousal boundaries and recover ≤5 s short-event recall (`85/190` missed).
- Once live Kaggle access/quota is verified, prepare and evaluate a single final-fit Candidate C + `C_infer_wake_mask` submission.
