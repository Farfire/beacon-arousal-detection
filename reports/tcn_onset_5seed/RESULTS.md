# Approach 39 Results — 5-Seed TCN-Only Onset-Contrast Upgrade (`enriched_onset15`) and Multi-Window (`past-5s + past-15s`) Ablation

**Date:** 2026-12-24
**Branch:** `experiment/2026-12-24-tcn-onset-5seed`
**Preregistration commit:** `b741ba6` (`reports/tcn_onset_5seed/PLAN.md`)
**Implementation commit:** `82f00db` (`experiments/tcn_onset_5seed_train.py`, `tcn_onset_5seed_eval.py`, `tcn_onset_5seed_audit.py`)
**Training runtime:** `3,094.9 s` (`51m 35s`, 104 new TCN fits on M1 Pro MPS, strictly 2 CPU threads, 0 warnings, 0 NaNs; plus 26 verified archived `s0, s1` fits from Approach 38 = 130 total TCN models)
**Evaluation & audit:** `reports/tcn_onset_5seed/summary.json`, `reports/tcn_onset_5seed/audit.json` (**PASSED**, 24 CSVs, `281,520` seconds each, 26 archived + 104 new models, `max_metric_diff = 0.00e+00`, 10/10 synthetic tests, exact `0.00e+00` control reproduction)
**Outcome:** **Strong exploratory lead — 5-seed `TCN_onset15_s04` decisively beats 5-seed `TCN_base_s04` (`+0.02051` LONO F1, `8/10` nights, worst `-0.00915`, LONO AP `0.89194`), and both `C_replace_tcn_onset15_5seed_infer_wake` (`0.80002` LONO / `0.74877` V1) and `C_replace_tcn_both_onset_5seed_infer_wake` (`0.80225` LONO / `0.76519` V1, `7/10` nights) exceed `0.80` LONO F1. Strict primary gate missed due to a single calibration threshold jump on LONO fold 3 (Night 3 `-0.03542`, `thr 0.4215 -> 0.2329`). No auto-promotion; ZERO Kaggle submissions (live Kaggle blocked).**

## 1. Headline Findings (Exploratory Development Scores)

1. **Decisive 1-to-1 matched 5-seed TCN breakthrough:** Completing `TCN_onset15` to 5 seeds (`s0..s4`, `cin = 246`, exact Candidate C `BCE(pos_weight=sqrt(neg/pos))`) decisively outperformed its 1-to-1 matched 5-seed 126-channel control `TCN_base_s04`:
   - **LONO:** **`0.77296 -> 0.79347` (`+0.02051` F1)**, **LONO AP `0.87830 -> 0.89194` (`+0.01364` — highest standalone AP in the project, beating the entire 15-model `C_infer_wake_mask` at `0.88379`)**, **8/10 nights improved**, worst night only **`-0.00915`** (Night 3 `+0.09050`, Night 1 `+0.05791`, Night 8 `+0.03603`, Night 4 `+0.02276`), short misses `74 -> 68/190`, FA runs `329 -> 260`, overlap FP `967 -> 881`.
   - **V1:** **`0.72803 -> 0.74363` (`+0.01560` F1)**, **V1 AP `0.84239 -> 0.86642` (`+0.02403`)**, short misses **`72 -> 51/190`** (new record low on V1).
   - **Calibration stability:** 5-seed ensembling reduced `TCN_onset15` calibration temperature $T$ from `1.806` (2 seeds) to `1.702` (5 seeds), close to `TCN_base_s04` (`1.632`).
2. **Primary 5-seed TCN swap beats `0.80` LONO and passes both pooled gates, but misses per-night gate on a single fold-3 threshold jump:**
   - Prespecified primary **`C_replace_tcn_onset15_5seed_infer_wake`** (`1/3 GRU_C + 1/3 TCN_onset15_5seed + 1/3 UNet_C` + zero-recalibration inference-only Wake mask) lifted **V1 by `+0.01530`** (`0.73348 -> 0.74877`, AP `0.85756 -> 0.87105`, FA `240 -> 204`) and **LONO by `+0.00560`** (`0.79443 -> 0.80002`, AP `0.88379 -> 0.89139`, **short misses `85 -> 67/190`, `-18`**, Night 5 reached **`0.90082`**).
   - Both pooled F1 thresholds passed (`LONO >= +0.005`, `V1 >= +0.010`), but the strict per-night gate missed (`6/0/4` vs `>= 7/10`, worst `-0.03542` on Night 3 vs `>= -0.015`). Root cause: on LONO fold 3 (calibration nights `[4, 5]`), the 201-quantile calibration threshold dropped sharply (`0.4215 -> 0.2329`), causing `-0.03542` on Night 3; under `exact_pr` (`thr = 0.3261`), Night 3 flipped to `+0.00191` (`0.76014`), though fold 6 then jumped to `thr = 0.7203` (`-0.03135`).
3. **Multi-window `past-5s + past-15s` TCN (`cin = 366`, 5 seeds):**
   - Standalone **`TCN_onset5_15_s04`** jumped **`+0.03454` on V1** (`0.72803 -> 0.76257`, FA `450 -> 303`, overlap FP `558 -> 435`) and **`+0.02008` on LONO** (`0.77296 -> 0.79304`, `7/10` nights), but trailed `TCN_onset15_s04` on threshold-free AP (`0.85433` vs `0.86642` V1; `0.88570` vs `0.89194` LONO), showing that adding 120 extra 5 s channels sharpens V1 precision while slightly diluting LONO ranking AP.
   - Preregistered diagnostic **`C_replace_tcn_both_onset_5seed_infer_wake`** (`1/3 GRU_C + 1/6 TCN_onset15_5seed + 1/6 TCN_onset5_15_5seed + 1/3 UNet_C` + infer Wake) achieved the strongest balanced result of Approach 39: **`0.76519` V1** (`+0.03171`, FA `240 -> 139`, overlap FP `584 -> 453`) and **`0.80225` LONO** (`+0.00782`, AP `0.89176`, short misses `85 -> 71/190`, **7/10 nights improved**, Night 3 `-0.03239` from the same fold-3 threshold drop `0.4215 -> 0.2419`).

## 2. Pooled Results — V1 (`configs/cv.json`) and LONO (`configs/lono_v1.json`)

| Variant | V1 F1 | V1 AP | V1 Short Miss | LONO F1 | LONO P | LONO R | LONO AP | LONO Short Miss | LONO FA Runs | LONO Overlap FP s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `TCN_base_s04` (ctrl) | 0.72803 | 0.84239 | 72/190 | 0.77296 | 0.73802 | 0.81137 | 0.87830 | 74/190 | 329 | 967 |
| `C_pointwise` (ctrl) | 0.72776 | 0.85182 | 83/190 | 0.78703 | 0.78738 | 0.78668 | 0.87830 | 85/190 | 190 | 741 |
| `C_infer_wake_mask` (lead ctrl) | 0.73348 | 0.85756 | 83/190 | 0.79443 | 0.80232 | 0.78668 | 0.88379 | 85/190 | 175 | 679 |
| `TCN_onset15_s01` (A38 ctrl) | 0.75308 | 0.85453 | 58/190 | 0.79414 | 0.76416 | 0.82656 | 0.88695 | 66/190 | 319 | 963 |
| `TCN_onset15_s04` | 0.74363 | 0.86642 | **51/190** | 0.79347 | 0.77576 | 0.81200 | **0.89194** | 68/190 | 260 | 881 |
| `C_replace_tcn_onset15_5seed_pointwise` | 0.74226 | 0.86500 | 81/190 | 0.79154 | 0.75895 | 0.82707 | 0.88534 | **67/190** | 216 | 944 |
| **`C_replace_tcn_onset15_5seed_infer_wake` (Primary)** | 0.74877 | **0.87105** | 81/190 | **0.80002** | 0.77469 | 0.82707 | 0.89139 | **67/190** | 196 | 872 |
| `C_replace_tcn_onset15_5seed_exact_pr_infer_wake` (diag) | 0.75292 | **0.87105** | 84/190 | 0.79964 | **0.80849** | 0.79099 | 0.89139 | 84/190 | 171 | **649** |
| `TCN_onset5_15_s04` | 0.76257 | 0.85433 | 70/190 | 0.79304 | 0.78744 | 0.79871 | 0.88570 | 74/190 | 256 | 776 |
| `C_replace_tcn_onset5_15_5seed_infer_wake` | 0.76347 | 0.86702 | 87/190 | 0.79590 | 0.78660 | 0.80542 | 0.89003 | 74/190 | 185 | 780 |
| `C_replace_tcn_both_onset_5seed_infer_wake` (diag) | **0.76519** | 0.87037 | 90/190 | **0.80225** | 0.78273 | 0.82276 | 0.89176 | 71/190 | 183 | 838 |
| `C_replace_tcn_onset5_15_5seed_exact_pr_infer_wake` (diag) | 0.75323 | 0.86702 | 89/190 | 0.79992 | 0.80552 | 0.79440 | 0.89003 | 83/190 | **167** | 673 |

## 3. LONO Per-Night Breakdown (Primary & Diagnostics vs `C_infer_wake_mask`)

| Night | `C_infer_wake_mask` | `C_replace_tcn_onset15_5seed_infer_wake` (Delta) | `C_replace_tcn_both_onset_5seed_infer_wake` (Delta) | `TCN_base_s04 -> TCN_onset15_s04` (Delta) |
|---:|---:|---:|---:|---:|
| 0 | 0.80323 | 0.84121 (`+0.03798`) | 0.84134 (`+0.03811`) | `0.83915 -> 0.83000` (`-0.00915`) |
| 1 | 0.81366 | 0.81356 (`-0.00010`) | 0.81638 (`+0.00273`) | `0.76579 -> 0.82370` (`+0.05791`) |
| 2 | 0.78591 | 0.78768 (`+0.00177`) | 0.78562 (`-0.00029`) | `0.77989 -> 0.79468` (`+0.01479`) |
| 3 | 0.75822 | 0.72280 (`-0.03542`, thr `0.2329`) | 0.72583 (`-0.03239`, thr `0.2419`) | `0.67307 -> 0.76357` (`+0.09050`) |
| 4 | 0.63765 | 0.65150 (`+0.01385`) | 0.65026 (`+0.01260`) | `0.61416 -> 0.63692` (`+0.02276`) |
| 5 | 0.88901 | **0.90082** (`+0.01181`) | 0.89890 (`+0.00989`) | `0.85791 -> 0.85891` (`+0.00100`) |
| 6 | 0.77592 | 0.78119 (`+0.00528`) | 0.78088 (`+0.00497`) | `0.72906 -> 0.72102` (`-0.00804`) |
| 7 | 0.79556 | 0.79646 (`+0.00090`) | 0.80045 (`+0.00489`) | `0.79369 -> 0.79871` (`+0.00502`) |
| 8 | 0.84135 | 0.82946 (`-0.01189`) | 0.85382 (`+0.01247`) | `0.81057 -> 0.84660` (`+0.03603`) |
| 9 | 0.77241 | 0.76976 (`-0.00265`) | 0.76471 (`-0.00771`) | `0.75232 -> 0.76689` (`+0.01457`) |

## 4. Calibration-Only NLL Temperature Diagnostics (LONO, 10 Folds)

| Model (epoch 32) | Mean $T$ | Min $T$ | Max $T$ | Interpretation |
|---|---:|---:|---:|---|
| `TCN_base_s04` | 1.632 | 1.326 | 1.928 | Overconfident |
| `TCN_onset15_s01` | 1.806 | 1.605 | 1.934 | Higher overconfidence (2 seeds) |
| `TCN_onset15_s04` | 1.702 | 1.509 | 1.823 | Stabilized by 5-seed ensembling (`-0.104` vs 2 seeds) |
| `TCN_onset5_15_s04` | 1.722 | 1.508 | 1.834 | Nearly identical to `onset15` |

## 5. Limitations & Next Hypothesis (Untested)

- **Limitations:** Only `TCN` was upgraded to `enriched_onset15`; `BiGRU` still uses 126-ch `enriched_v1` (MPS GRU falls back to CPU), and `1D U-Net` overfit 246 channels in Approach 38 without extra regularization. All 10 labelled nights have been reused across selection rounds (exploratory development scores only).
- **Next hypothesis (untested):**
  1. **Stabilize calibration threshold selection** (e.g., bootstrap/smoothed calibration-F1 curve or calibration-only temperature-scaled ensemble weighting of `GRU_C + TCN_onset15 + UNet_C`) so 2-night calibration noise on fold 3 (`thr 0.42 -> 0.23`) cannot wipe out `+0.008` to `+0.014` AP gains, AND test **stronger-regularized `1D U-Net` (`dropout=0.25–0.30` or 1×1 input bottleneck `246 -> 64`)** on `enriched_onset15` + **`BiGRU` on `enriched_onset15`** once HubIA DGX GPU access returns.
  2. Once live Kaggle access/quota is verified, prepare a single final-fit submission comparing `C_infer_wake_mask` vs the validated `C_replace_tcn_onset15_5seed_infer_wake` / `C_replace_tcn_both_onset_5seed_infer_wake` upgrade.
