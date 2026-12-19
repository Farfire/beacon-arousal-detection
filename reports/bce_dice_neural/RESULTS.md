# Approach 37 Results — Masked BCE + Soft-Dice Loss for Full-Night Neural Arousal Segmentation

**Date:** 2026-12-19
**Branch:** `experiment/2026-12-19-bce-dice-neural`
**Preregistration commit:** `155301b` (`reports/bce_dice_neural/PLAN.md`)
**Training runtime:** `1,533.7 s` (`25m 41s`, 52 fits on M1 Pro MPS, strictly 2 CPU threads, 0 warnings, 0 NaNs)
**Evaluation & audit:** `reports/bce_dice_neural/summary.json`, `reports/bce_dice_neural/audit.json` (**PASSED**, 24 CSVs, `281,520` seconds each, `max_metric_diff = 0.00e+00`, 5/5 synthetic tests, exact `0.00e+00` control reproduction)
**Outcome:** **Dropped (primary gate failed); no promotion, ZERO Kaggle submissions.**

## 1. Headline Findings (Exploratory Development Scores)

1. **Primary gate failed:** `C_plus_dice_50_50_infer_wake` (`0.5 * C_5seed + 0.5 * TCN_UNet_bce_dice_s01` + zero-recalibration inference-only Wake mask) lifted V1 pooled F1 by **`+0.01005`** (`0.73348 -> 0.74353`) and cut LONO $\le 5\text{ s}$ short-event misses by **`-13`** (`85/190 -> 72/190`, Recall `0.78668 -> 0.80377`), but slightly trailed `C_infer_wake_mask` on LONO pooled F1 (**`0.79372`** vs `0.79443`, **`-0.00070`**, 4/0/6 nights improved/tied/regressed, worst night `-0.04050` on night 6), adding `+39` unmatched false-alarm runs (`175 -> 214`) and `+55` overlap FP seconds (`679 -> 734`).
2. **Falsified calibration-improvement hypothesis:** Contrary to our preregistered hypothesis, replacing `BCE(pos_weight=sqrt)` with `0.5 * BCE(pw=1.0) + 0.5 * SoftDice` made **both** architectures **more overconfident** (bimodal 0/1 probability push from Soft-Dice): calibration-only NLL temperature $T$ across all 10 LONO folds rose from **`1.737 -> 2.244`** on TCN and from **`0.902 -> 1.252`** on 1D U-Net.
3. **Strong architecture divergence (TCN vs 1D U-Net):**
   - **TCN (`L=256`, `B=64`, `183k` params):** `TCN_bce_dice_s01` achieved the **lowest short-event miss count ever recorded** on Beacon (**`57/190`** V1 vs `68/190` matched BCE; **`60/190`** LONO vs `66/190`), cut LONO overlap boundary FP seconds by **`-12.1%`** (`1,003 -> 882`), and matched BCE on pooled F1 (`0.72877` vs `0.72694` V1; `0.77366` vs `0.77430` LONO), at the cost of higher unmatched FA runs (`369 -> 425` LONO).
   - **1D U-Net (`L=2048`, `B=8`, `2.64M` params):** `UNet_bce_dice_s01` regressed sharply on both protocols (V1 F1 `0.71854 -> 0.68463`, AP `0.80235 -> 0.72264`; LONO F1 `0.77421 -> 0.75300`, AP `0.84183 -> 0.80944`, night 6 `-0.0523`). Small batch size (`B=8`) and large capacity caused Soft-Dice's bimodal gradient to degrade ranking resolution and drag down the 50/50 ensemble.

## 2. Pooled Results — V1 (`configs/cv.json`) and LONO (`configs/lono_v1.json`)

| Variant | V1 F1 | V1 AP | V1 Short Miss | LONO F1 | LONO P | LONO R | LONO AP | LONO Short Miss | LONO FA Runs | LONO Overlap FP s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `TCN_bce_pwsqrt_s01` (ctrl) | 0.72694 | 0.83000 | 68/190 | 0.77430 | 0.73589 | 0.81694 | 0.87325 | 66/190 | 369 | 1,003 |
| `TCN_bce_dice_s01` | 0.72877 | 0.82623 | **57/190** | 0.77366 | 0.73752 | 0.81352 | 0.86952 | **60/190** | 425 | 882 |
| `UNet_bce_pwsqrt_s01` (ctrl) | 0.71854 | 0.80235 | 93/190 | 0.77421 | 0.76428 | 0.78440 | 0.84183 | 86/190 | 175 | 878 |
| `UNet_bce_dice_s01` | 0.68463 | 0.72264 | 100/190 | 0.75300 | 0.74361 | 0.76263 | 0.80944 | 86/190 | 207 | 882 |
| `TCN_UNet_bce_pwsqrt_s01` (ctrl) | 0.75020 | 0.83440 | 90/190 | 0.77892 | 0.74449 | 0.81669 | 0.87204 | 74/190 | 263 | 990 |
| `TCN_UNet_bce_dice_s01` | 0.72476 | 0.79479 | 75/190 | 0.76262 | 0.75371 | 0.77174 | 0.85690 | 72/190 | 268 | 797 |
| `C_pointwise` (ctrl) | 0.72776 | 0.85182 | 83/190 | 0.78703 | 0.78738 | 0.78668 | 0.87830 | 85/190 | 190 | 741 |
| `C_infer_wake_mask` (lead ctrl) | 0.73348 | 0.85756 | 83/190 | **0.79443** | 0.80232 | 0.78668 | **0.88379** | 85/190 | **175** | **679** |
| `C_plus_dice_50_50_pointwise` | 0.73884 | 0.85045 | 74/190 | 0.78801 | 0.77285 | 0.80377 | 0.87864 | 72/190 | 228 | 791 |
| **`C_plus_dice_50_50_infer_wake` (Primary)** | **0.74353** | 0.85562 | 74/190 | 0.79372 | 0.78392 | 0.80377 | 0.88364 | 72/190 | 214 | 734 |
| `C_replace_tcn_unet_dice_infer_wake` | 0.73328 | 0.84880 | 79/190 | 0.79171 | 0.78084 | 0.80289 | 0.87946 | 70/190 | 230 | 730 |
| `C_plus_dice_50_50_exact_pr_infer_wake` | 0.74492 | 0.85562 | 80/190 | 0.79058 | 0.78067 | 0.80073 | 0.88364 | 76/190 | 213 | 739 |

## 3. LONO Per-Night Breakdown (`C_plus_dice_50_50_infer_wake` vs `C_infer_wake_mask`)

| Night | `C_infer_wake_mask` | `C_plus_dice_50_50_infer_wake` | Delta | `TCN_bce -> TCN_dice` | `UNet_bce -> UNet_dice` |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.80323 | 0.83270 | `+0.02948` | `0.83451 -> 0.83094` | `0.79542 -> 0.74896` |
| 1 | 0.81366 | 0.81006 | `-0.00360` | `0.75789 -> 0.79330` | `0.78523 -> 0.75359` |
| 2 | 0.78591 | 0.77462 | `-0.01129` | `0.78189 -> 0.76764` | `0.75574 -> 0.74068` |
| 3 | 0.75822 | 0.76529 | `+0.00707` | `0.68493 -> 0.70121` | `0.73982 -> 0.72822` |
| 4 | 0.63765 | 0.62677 | `-0.01088` | `0.61447 -> 0.58600` | `0.59893 -> 0.56344` |
| 5 | 0.88901 | 0.89284 | `+0.00383` | `0.84832 -> 0.85365` | `0.85263 -> 0.85465` |
| 6 | 0.77592 | 0.73542 | `-0.04050` | `0.74056 -> 0.73023` | `0.78854 -> 0.73624` |
| 7 | 0.79556 | 0.82051 | `+0.02496` | `0.79300 -> 0.80298` | `0.76734 -> 0.79258` |
| 8 | 0.84135 | 0.82700 | `-0.01436` | `0.80990 -> 0.81907` | `0.79651 -> 0.80824` |
| 9 | 0.77241 | 0.76125 | `-0.01117` | `0.75286 -> 0.73090` | `0.73369 -> 0.72549` |

## 4. Calibration-Only NLL Temperature Diagnostics (LONO, 10 Folds)

| Model (`s0, s1`, epoch 32) | Mean $T$ | Min $T$ | Max $T$ | Interpretation |
|---|---:|---:|---:|---|
| `TCN_bce_pwsqrt_s01` | 1.737 | 1.455 | 1.990 | Overconfident |
| `TCN_bce_dice_s01` | 2.244 | 1.953 | 2.490 | **More** overconfident (`+0.507`) |
| `UNet_bce_pwsqrt_s01` | 0.902 | 0.820 | 0.957 | Mildly underconfident |
| `UNet_bce_dice_s01` | 1.252 | 1.120 | 1.342 | Overconfident (`+0.350`) |

## 5. Limitations & Next Hypothesis (Untested)

- **Limitations:** Only 2 seeds (`s0, s1`) were trained locally on MPS; `BiGRU` was not trained with Soft-Dice due to CPU-only fallback speed. All 10 labelled nights have been reused across selection rounds (exploratory development scores only).
- **Next hypothesis (untested):** Do **not** apply Soft-Dice to 1D U-Net (`L=2048, B=8`). Instead:
  1. Test **TCN-only** focal / label-smoothed BCE or lower-weight Soft-Dice (`0.8 * BCE + 0.2 * SoftDice`) paired with **calibration-only temperature scaling** before blending with Candidate C, or a **multi-scale / finer-resolution input representation** (e.g., 0.5 s / sub-second spectral-shift features or explicit short-window onset contrast features fed into the full-night TCN/BiGRU/U-Net) to improve discrimination rather than loss reweighting alone.
  2. Once live Kaggle access/quota is verified, prepare and evaluate a single final-fit Candidate C + `C_infer_wake_mask` submission (zero added degrees of freedom, 0/10 local regressions).
