# Approach 38 Results — Explicit Short-Window Onset Contrast Inputs (`enriched_v1 + past-15s delta`) for Full-Night Neural Arousal Detection

**Date:** 2026-12-20
**Branch:** `experiment/2026-12-20-onset-contrast-neural`
**Preregistration commit:** `38f5966` (`reports/onset_contrast_neural/PLAN.md`)
**Implementation commit:** `a43efd6` (`experiments/onset_contrast_train.py`, `onset_contrast_eval.py`, `onset_contrast_audit.py`)
**Training runtime:** `1,547.9 s` (`25m 48s`, 52 fits on M1 Pro MPS, strictly 2 CPU threads, 0 warnings, 0 NaNs)
**Evaluation & audit:** `reports/onset_contrast_neural/summary.json`, `reports/onset_contrast_neural/audit.json` (**PASSED**, 24 CSVs, `281,520` seconds each, 52 model artifacts, `max_metric_diff = 0.00e+00`, 5/5 synthetic tests, exact `0.00e+00` control reproduction)
**Outcome:** **Strong exploratory lead — first Beacon neural configuration to exceed `0.80` LONO pooled F1 (`0.80195` primary, `0.80575` diagnostic); strict prespecified primary gate missed by 1 night (`6/10` vs `>= 7/10`) and `0.00172` worst-night margin (`-0.01672` vs `>= -0.015`). No auto-promotion; ZERO Kaggle submissions (live Kaggle blocked).**

## 1. Headline Findings (Exploratory Development Scores)

1. **Major single-variable TCN breakthrough:** Adding 120 pre-`rankgauss` strictly causal past-15 s onset-contrast channels (`M_t - mean(M_{t-15..t-1})`) under the exact Candidate C `BCE(pos_weight=sqrt(neg/pos))` loss lifted standalone 2-seed **`TCN_onset15_s01`** over its 1-to-1 matched 126-channel control `TCN_base_s01` by **`+0.02614` V1 F1** (`0.72694 -> 0.75308`, V1 AP `+0.02453` to `0.85453`, short misses `68 -> 58/190`, FA runs `522 -> 446`) and **`+0.01984` LONO F1** (`0.77430 -> 0.79414`, LONO AP `+0.01370` to `0.88695`, **7/10 nights improved**, Night 1 `+0.07257`, Night 3 `+0.07944`, worst night `-0.01251`). Standalone 2-seed `TCN_onset15_s01` (`0.79414`) nearly matched the entire 15-model Candidate C + Wake mask (`0.79443`).
2. **Clear architecture divergence (`TCN` vs `1D U-Net`):** On the 2.66M-parameter `1D U-Net` (`L=2048, B=8`), doubling input channels from `126` to `246` improved V1 (`0.71854 -> 0.73384`, `+0.01530`, short misses `93 -> 83/190`) but regressed LONO (`0.77421 -> 0.76466`, `-0.00955`, AP `0.84183 -> 0.81413`, night 6 `-0.07002`). Calibration temperature $T$ remained virtually unchanged on both architectures (`TCN`: `1.737 -> 1.806`, `U-Net`: `0.902 -> 0.881`), confirming no calibration collapse.
3. **First >0.80 LONO pooled F1, strict primary gate narrowly missed:**
   - Prespecified primary **`C_plus_onset15_50_50_infer_wake`** (`0.5 * C_5seed + 0.5 * TCN_UNet_onset15_s01` + zero-recalibration inference-only Wake mask) jumped **`+0.02999` on V1** (`0.73348 -> 0.76347`, AP `0.85756 -> 0.87138`) and **`+0.00752` on LONO** (`0.79443 -> 0.80195`, AP **`0.89346`**, `+0.00967`), cutting LONO $\le 5\text{ s}$ short-event misses by **`-16`** (`85/190 -> 69/190`, Recall `0.78668 -> 0.83479`). However, it missed the strict preregistered per-night gate (`6/0/4` improved/tied/regressed vs `>= 7/10`; worst night `-0.01672` on night 3 vs `>= -0.015`), primarily because `UNet_onset15_s01` dragged down 4 nights.
   - Preregistered diagnostic **`C_replace_tcn_unet_onset15_infer_wake`** (`1/3 * GRU_C_5seed + 1/3 * TCN_onset15_s01 + 1/3 * UNet_onset15_s01` + inference-only Wake mask) reached **`0.76954` V1** (`+0.03606` vs `C_infer_wake_mask`, FA runs `240 -> 156`, overlap FP `584 -> 417`) and **`0.80575` LONO** (`+0.01132` vs `C_infer_wake_mask`, **7/10 LONO nights improved**, short misses `85 -> 75/190`, Night 3 `+0.04999`).
   - Preregistered diagnostic **`C_plus_onset15_50_50_exact_pr_infer_wake`** reached **`0.80402` LONO** (AP `0.89346`, P `0.80250`, R `0.80555`, FA runs `179`) and `0.76282` V1.

## 2. Pooled Results — V1 (`configs/cv.json`) and LONO (`configs/lono_v1.json`)

| Variant | V1 F1 | V1 AP | V1 Short Miss | LONO F1 | LONO P | LONO R | LONO AP | LONO Short Miss | LONO FA Runs | LONO Overlap FP s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `TCN_base_s01` (ctrl) | 0.72694 | 0.83000 | 68/190 | 0.77430 | 0.73589 | 0.81694 | 0.87325 | 66/190 | 369 | 1,003 |
| `TCN_onset15_s01` | **0.75308** | **0.85453** | **58/190** | **0.79414** | 0.76416 | 0.82656 | **0.88695** | 66/190 | 319 | 963 |
| `UNet_base_s01` (ctrl) | 0.71854 | 0.80235 | 93/190 | 0.77421 | 0.76428 | 0.78440 | 0.84183 | 86/190 | 175 | 878 |
| `UNet_onset15_s01` | 0.73384 | 0.78900 | 83/190 | 0.76466 | 0.73893 | 0.79225 | 0.81413 | 87/190 | 197 | 1,039 |
| `TCN_UNet_base_s01` (ctrl) | 0.75020 | 0.83440 | 90/190 | 0.77892 | 0.74449 | 0.81669 | 0.87204 | 74/190 | 263 | 990 |
| `TCN_UNet_onset15_s01` | 0.76932 | 0.84004 | 76/190 | 0.78621 | 0.76391 | 0.80985 | 0.86918 | 77/190 | 213 | 961 |
| `C_pointwise` (ctrl) | 0.72776 | 0.85182 | 83/190 | 0.78703 | 0.78738 | 0.78668 | 0.87830 | 85/190 | 190 | 741 |
| `C_infer_wake_mask` (lead ctrl) | 0.73348 | 0.85756 | 83/190 | 0.79443 | 0.80232 | 0.78668 | 0.88379 | 85/190 | **175** | **679** |
| `C_plus_onset15_50_50_pointwise` | 0.75698 | 0.86489 | 70/190 | 0.79427 | 0.75750 | 0.83479 | 0.88810 | **69/190** | 220 | 993 |
| **`C_plus_onset15_50_50_infer_wake` (Primary)** | 0.76347 | **0.87138** | 70/190 | **0.80195** | 0.77159 | 0.83479 | **0.89346** | **69/190** | 206 | 912 |
| `C_replace_tcn_unet_onset15_infer_wake` (diag) | **0.76954** | 0.86643 | 85/190 | **0.80575** | 0.78861 | 0.82365 | 0.88862 | 75/190 | 187 | 847 |
| `C_plus_onset15_50_50_exact_pr_infer_wake` (diag) | 0.76282 | **0.87138** | 75/190 | 0.80402 | 0.80250 | 0.80555 | **0.89346** | 81/190 | 179 | 707 |

## 3. LONO Per-Night Breakdown

| Night | `C_infer_wake_mask` | `C_plus_onset15_50_50_infer_wake` | Delta | `C_replace_tcn_unet_onset15_infer_wake` | `TCN_base -> TCN_onset15` | `UNet_base -> UNet_onset15` |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.80323 | 0.84011 | `+0.03688` | 0.82228 (`+0.01905`) | `0.83451 -> 0.82200` (`-0.01251`) | `0.79542 -> 0.78521` (`-0.01021`) |
| 1 | 0.81366 | 0.81066 | `-0.00300` | 0.82799 (`+0.01433`) | `0.75789 -> 0.83046` (`+0.07257`) | `0.78523 -> 0.76630` (`-0.01892`) |
| 2 | 0.78591 | 0.78869 | `+0.00278` | 0.78487 (`-0.00104`) | `0.78189 -> 0.78950` (`+0.00761`) | `0.75574 -> 0.76490` (`+0.00917`) |
| 3 | 0.75822 | 0.74150 | `-0.01672` | 0.80821 (`+0.04999`) | `0.68493 -> 0.76437` (`+0.07944`) | `0.73982 -> 0.77039` (`+0.03056`) |
| 4 | 0.63765 | 0.62986 | `-0.00779` | 0.63609 (`-0.00157`) | `0.61447 -> 0.61856` (`+0.00409`) | `0.59893 -> 0.59117` (`-0.00776`) |
| 5 | 0.88901 | 0.89494 | `+0.00593` | 0.89508 (`+0.00607`) | `0.84832 -> 0.85279` (`+0.00447`) | `0.85263 -> 0.82482` (`-0.02781`) |
| 6 | 0.77592 | 0.78272 | `+0.00681` | 0.77826 (`+0.00235`) | `0.74056 -> 0.77198` (`+0.03141`) | `0.78854 -> 0.71852` (`-0.07002`) |
| 7 | 0.79556 | 0.80226 | `+0.00670` | 0.80452 (`+0.00896`) | `0.79300 -> 0.78959` (`-0.00341`) | `0.76734 -> 0.77465` (`+0.00731`) |
| 8 | 0.84135 | 0.84229 | `+0.00093` | 0.84271 (`+0.00135`) | `0.80990 -> 0.84051` (`+0.03061`) | `0.79651 -> 0.82662` (`+0.03011`) |
| 9 | 0.77241 | 0.75910 | `-0.01332` | 0.75427 (`-0.01815`) | `0.75286 -> 0.75168` (`-0.00119`) | `0.73369 -> 0.70506` (`-0.02862`) |

## 4. Calibration-Only NLL Temperature Diagnostics (LONO, 10 Folds)

| Model (`s0, s1`, epoch 32) | Mean $T$ | Min $T$ | Max $T$ | Interpretation |
|---|---:|---:|---:|---|
| `TCN_base_s01` | 1.737 | 1.455 | 1.990 | Overconfident |
| `TCN_onset15_s01` | 1.806 | 1.605 | 1.934 | Similar overconfidence (`+0.069`) |
| `UNet_base_s01` | 0.902 | 0.820 | 0.957 | Mildly underconfident |
| `UNet_onset15_s01` | 0.881 | 0.806 | 0.997 | Unchanged (`-0.021`) |

## 5. Limitations & Next Hypothesis (Untested)

- **Limitations:** Only 2 seeds (`s0, s1`) were trained locally on MPS; `BiGRU` was not trained on `enriched_onset15` due to CPU-only fallback speed. All 10 labelled nights have been reused across selection rounds (exploratory development scores only).
- **Next hypothesis (untested):**
  1. **Preregister a 5-seed `TCN_onset15` (and optionally multi-window past-5s + past-15s onset contrast on `TCN`) replacing ONLY the baseline `TCN` inside Candidate C** — keeping the stronger 126-channel baseline `1D U-Net` (`0.77421` vs `0.76466` LONO) and 5-seed `BiGRU` — paired with zero-recalibration inference-only Wake masking (`C_infer_wake_mask`). Because `TCN_onset15` alone gained `+0.01984` LONO (`7/10` nights, worst `-0.01251`) and `+0.02614` V1 while `UNet_onset15` regressed `-0.00955` LONO, isolating onset contrast to `TCN` (and testing `BiGRU` on HubIA DGX when available) is the highest-leverage path toward verified `>= 0.81` F1.
  2. Once live Kaggle access/quota is verified, prepare a single final-fit submission (comparing `C_infer_wake_mask` vs the validated `TCN_onset15` upgrade).
