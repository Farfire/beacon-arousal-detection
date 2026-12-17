# Approach 35 Results: Zero-Recalibration Inference-Only Wake Masking and Exact-PR Thresholding on Frozen Candidate C (2026-12-17)

All scores are **exploratory development scores** on the 10 labelled nights (reused across prior approaches), evaluated on the exact frozen 5-seed neural probability banks of Candidate C (Approach 31, `experiment/2026-12-11-fullnight-neural`, `b5af0ef`). Zero retraining, zero external downloads, and zero Kaggle submissions occurred. [Preregistered plan](PLAN.md) · [Aggregate metrics](summary.json) · [Independent audit](audit.json) · Code on branch `experiment/2026-12-17-infer-wake-mask`.

---

## 1. Summary Table (V1 and LONO)

The matched control `C_pointwise` reproduced Candidate C to `0.00e+00` float delta on both protocols (`0.72776` V1, `0.78703` LONO). `C_infer_wake_mask` and `C_infer_wake_gap1` used **exact identical** calibration thresholds to `C_pointwise` on every fold (verified `0.00e+00` threshold diff).

### V1 (`configs/cv.json`, 3 folds, 1 calibration night/fold)

| Candidate | Pooled F1 | Delta vs C | Precision | Recall | AP | Nights > C / = / < | Short misses (≤5 s) | Unmatched FA runs | Overlap FP sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C_pointwise` (Control) | 0.72776 | – | 0.75996 | 0.69819 | 0.85182 | – | 83/190 | 253 | 640 |
| **`C_infer_wake_mask` (Primary)** | **0.73348** | **+0.00571** | 0.77252 | 0.69819 | **0.85756** | 6 / 4 / **0** | 83/190 | 240 | **584** |
| `C_exact_pr_infer_wake_mask` | 0.74159 | +0.01383 | **0.78419** | 0.70338 | **0.85756** | 7 / 0 / 3 | 83/190 | 221 | 587 |
| `C_infer_wake_gap1` | 0.73508 | +0.00732 | 0.77161 | 0.70186 | **0.85756** | **8** / 1 / 1 | 83/190 | **220** | 594 |
| `C_exact_pr_plateau_infer_wake` | **0.74289** | **+0.01513** | 0.78365 | **0.70617** | **0.85756** | 7 / 1 / 2 | 83/190 | 221 | 591 |
| `C_macro_cal_exact_pr_infer_wake` | 0.74159 | +0.01383 | **0.78419** | 0.70338 | **0.85756** | 7 / 0 / 3 | 83/190 | 221 | 587 |

### LONO (`configs/lono_v1.json`, 10 folds, 2 calibration nights/fold)

| Candidate | Pooled F1 | Delta vs C | Precision | Recall | AP | Nights > C / = / < | Short misses (≤5 s) | Unmatched FA runs | Overlap FP sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C_pointwise` (Control) | 0.78703 | – | 0.78738 | 0.78668 | 0.87830 | – | 85/190 | 190 | 741 |
| **`C_infer_wake_mask` (Primary)** | **0.79443** | **+0.00740** | **0.80232** | 0.78668 | **0.88379** | **8** / 2 / **0** | 85/190 | 175 | **679** |
| `C_exact_pr_infer_wake_mask` | **0.79848** | **+0.01145** | 0.80015 | 0.79681 | **0.88379** | 6 / 0 / 4 | 86/190 | 178 | 696 |
| `C_infer_wake_gap1` | 0.79433 | +0.00730 | 0.80134 | 0.78744 | **0.88379** | **8** / 1 / 1 | 85/190 | **164** | **679** |
| `C_exact_pr_plateau_infer_wake` | 0.79801 | +0.01098 | 0.79480 | **0.80124** | **0.88379** | 5 / 0 / 5 | 85/190 | 176 | 729 |
| `C_macro_cal_exact_pr_infer_wake` | 0.79056 | +0.00353 | 0.79656 | 0.78466 | **0.88379** | 5 / 0 / 5 | 85/190 | 172 | 680 |

---

## 2. Key Findings

1. **Primary `C_infer_wake_mask` passes every preregistered consistency gate on both protocols with 0/10 regressed nights.**
   - **V1:** Pooled F1 rose `0.72776 -> 0.73348` (`+0.00571`), AP `0.85182 -> 0.85756`, 6/10 nights improved, 4/10 tied, **0/10 regressed**.
   - **LONO:** Pooled F1 rose `0.78703 -> 0.79443` (`+0.00740`), Precision `0.78738 -> 0.80232` (`+0.01494`), Recall identically preserved (`0.78668`), AP `0.87830 -> 0.88379`, **8/10 nights improved, 2/10 tied, 0/10 regressed**.
   - Per-night LONO deltas (`C_infer_wake_mask` minus `C_pointwise`, nights 0–9): `[+0.0003, +0.0069, 0.0000, +0.0052, +0.0064, +0.0452, +0.0045, +0.0044, +0.0015, 0.0000]`.
   - Eliminating masked recalibration completely resolved Approach 34's LONO night-3 failure: night 3 flipped from `-0.0653` (Approach 34 `C_post_wake_mask`) to **`+0.0052`**.
   - Unmatched false-alarm runs dropped from `190 -> 175` (LONO) and `253 -> 240` (V1), and overlap over-predicted seconds dropped from `741 -> 679` (LONO) and `640 -> 584` (V1), with zero loss in short-event recall (`85/190` LONO, `83/190` V1).

2. **Combining unmasked exact PR thresholding with inference-only Wake masking (`C_exact_pr_infer_wake_mask`) reaches `0.79848` LONO (`+0.01145` vs C) and `0.74159` V1 (`+0.01383` vs C).**
   - On LONO, `C_exact_pr_infer_wake_mask` improved 6/10 nights (`+0.0282` night 0, `+0.0207` night 1, `+0.0448` night 5) and kept its worst per-night regression to only `-0.0040` (night 9).
   - Plateau-median smoothing (`C_exact_pr_plateau_infer_wake`) reached the highest V1 F1 (`0.74289`, `+0.01513`, 7/1/2) and near-identical LONO F1 (`0.79801`, `+0.01098`, 5/0/5) while preserving `85/190` short-event misses.
   - Equal-weighting individual calibration nights' thresholds (`C_macro_cal_exact_pr_infer_wake`) underperformed pooled exact PR on LONO (`0.79056`, nights 6 `-0.0264` and 9 `-0.0206`), showing that low-arousal single calibration nights have noisier individual optima than pooled two-night calibration.
   - Adding non-Wake 1-second gap closure (`C_infer_wake_gap1`) cut LONO unmatched FA runs further (`175 -> 164`) but gave virtually identical LONO F1 (`0.79433`, `-0.00010` vs `C_infer_wake_mask`) with 1 minor night regression (`-0.0007` on night 2).

---

## 3. Audit, Provenance, and Decision

- **Independent audit (`reports/infer_wake_mask/audit.json`):** `PASS` (`max_metric_diff = 0.00e+00`, runtime `3.768 s`). Verified all 12 prediction CSVs (281,520 seconds each), exact raw targets, fold assignments, exact Candidate C reproduction (`0.00e+00` delta), exact identical thresholds between `C_pointwise` and `C_infer_wake_mask` / `C_infer_wake_gap1`, zero fit-night Wake positives, zero Wake predictions across all masked variants, and all 5 synthetic unit tests.
- **Runtime & resources:** `9.991 s` evaluation + `3.768 s` audit, strictly 2 CPU threads (`OMP_NUM_THREADS=2`), zero GPU usage, zero warnings. Full per-second prediction CSVs remain git-ignored in `artifacts/infer_wake_mask/`.
- **Decision:** **Promising exploratory lead; not auto-promoted and ZERO Kaggle submissions.** Live Kaggle verification is blocked (`kaggle` CLI absent, `~/.kaggle/` absent, leaderboard HTTP 404, submissions API HTTP 401), so current rank, submission history, quota, and reset remain unverified. Candidate C (`0.75953` public F1, 2026-12-12) remains the public reference; `0.81` remains unmeasured.
- **Next hypothesis (untested):**
  1. Once live Kaggle access/quota is verified, prepare and evaluate a single final-fit Candidate C + `C_infer_wake_mask` (zero-recalibration inference-only Wake mask) submission — zero added degrees of freedom, 0/10 regressions on both V1 and LONO, `+0.00740` LONO F1.
  2. Train neural models on `enriched_v1` with **BCE + Soft-Dice loss** (via HubIA DGX) to sharpen event boundaries and recover ≤5 s short-event recall (`85/190` missed by Candidate C) directly.
