# Approach 34 Results: Post-Threshold Wake Gating and Calibration Grid Resolution on Frozen Candidate C (2026-12-15)

All scores are **exploratory development scores** on the 10 labelled nights (reused across prior approaches), evaluated on the exact frozen 5-seed neural score banks of Candidate C (Approach 31, `experiment/2026-12-11-fullnight-neural`, `b5af0ef`). Zero retraining, zero external downloads, and zero Kaggle submissions occurred. [Preregistered plan](PLAN.md) · [Aggregate metrics](summary.json) · [Independent audit](audit.json) · Code on branch `experiment/2026-12-15-wake-postmask-calibration`.

---

## 1. Summary Table (V1 and LONO)

Both matched controls reproduced prior runs to `0.00e+00` float delta: `C_pointwise` matched Candidate C (`0.72776` V1, `0.78703` LONO) and `C_pre_wake_mask` matched Approach 33's `C_wake_mask` (`0.73449` V1, `0.78077` LONO).

### V1 (`configs/cv.json`, 3 folds, 1 calibration night/fold)

| Candidate | Pooled F1 | Precision | Recall | AP | Nights > C / = / < | Short misses (≤5 s) | Unmatched FA runs | Overlap FP sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C_pointwise` (Control) | 0.72776 | 0.75996 | 0.69819 | 0.85182 | – | 83/190 | 253 | 640 |
| `C_pre_wake_mask` (A33 baseline) | 0.73449 | 0.77183 | 0.70060 | **0.85756** | 6 / 3 / 1 | 83/190 | 242 | 587 |
| **`C_post_wake_mask` (Primary)** | **0.73348** | 0.77252 | 0.69819 | **0.85756** | 6 / 4 / **0** | 83/190 | 240 | 584 |
| `C_nonwake_grid_wake_mask` | 0.73500 | **0.79116** | 0.68629 | **0.85756** | 5 / 0 / 5 | 85/190 | **198** | **560** |
| `C_exact_pr_pointwise` | 0.73624 | 0.77231 | **0.70338** | 0.85182 | 6 / 0 / 4 | 83/190 | 233 | 641 |
| `C_exact_pr_wake_mask` | **0.74159** | 0.78419 | **0.70338** | **0.85756** | 7 / 0 / 3 | 83/190 | 221 | 587 |
| `C_post_wake_gap1` | 0.73508 | 0.77161 | 0.70186 | **0.85756** | **8** / 1 / 1 | 83/190 | 220 | 594 |

### LONO (`configs/lono_v1.json`, 10 folds, 2 calibration nights/fold)

| Candidate | Pooled F1 | Precision | Recall | AP | Nights > C / = / < | Short misses (≤5 s) | Unmatched FA runs | Overlap FP sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C_pointwise` (Control) | 0.78703 | **0.78738** | 0.78668 | 0.87830 | – | 85/190 | **190** | **741** |
| `C_pre_wake_mask` (A33 baseline) | 0.78077 | 0.76631 | 0.79580 | **0.88379** | **8** / 0 / 2 | **81/190** | 204 | 813 |
| **`C_post_wake_mask` (Primary)** | **0.78356** | 0.77337 | 0.79402 | **0.88379** | 6 / 2 / 2 | **81/190** | 203 | 770 |
| `C_nonwake_grid_wake_mask` | 0.78968 | 0.78122 | 0.79833 | **0.88379** | 4 / 0 / 6 | 83/190 | 197 | 750 |
| `C_exact_pr_pointwise` | **0.79140** | 0.78606 | 0.79681 | 0.87830 | 4 / 0 / 6 | 86/190 | 192 | 755 |
| `C_exact_pr_wake_mask` | 0.78789 | 0.77099 | **0.80555** | **0.88379** | 6 / 0 / 4 | 82/190 | 203 | 802 |
| `C_post_wake_gap1` | 0.78340 | 0.77246 | 0.79466 | **0.88379** | 6 / 1 / 3 | **81/190** | 192 | 770 |

---

## 2. Key Findings and Failure Mechanism

1. **Primary `C_post_wake_mask` partially recovers LONO (`0.78077 -> 0.78356`) and has zero regressions on V1 (`0.72776 -> 0.73348`, 6/10 improved, 0/10 regressed), but still trails Candidate C on LONO (`-0.00347`, 6/10 improved, 2 tied, 2 regressed).**
   - This **falsifies** Approach 33's hypothesis that collapsed 201-quantile grid points were the primary cause of the LONO night-3 drop. Even with the exact unmasked 201-quantile grid (`C_post_wake_mask`), LONO night 3 still regressed `-0.0653` (`thr` dropped `0.4215 -> 0.1788`), and under exact PR thresholding (`C_exact_pr_wake_mask`), night 3 regressed `-0.0750` (`thr` dropped `0.3902 -> 0.1570`).
   - Per-night LONO deltas (`C_post_wake_mask` minus `C_pointwise`, nights 0–9): `[+0.0003, +0.0069, 0.0000, -0.0653, -0.0024, +0.0452, +0.0045, +0.0044, +0.0015, 0.0000]`.

2. **True causal mechanism of the LONO night-3 regression (threshold-shift artifact from masked calibration):**
   - On LONO fold 3's calibration nights (`[4, 5]`), the score band `[0.1788, 0.4215)` contains `293` seconds: **`79` Wake** (all negative), `104` non-Wake positives, and `110` non-Wake negatives.
   - Without Wake masking, band precision is `104 / 293 = 35.5%` (below $F_1^*/2$, Lipton et al. 2014), so unmasked calibration keeps the threshold at `0.4215`.
   - With Wake masking during calibration, removing those `79` Wake false positives raises band precision to `104 / 214 = 48.6%` (above $F_1^*/2$), pulling the calibration-optimal threshold down to `0.1788`.
   - On held-out validation night `3`, the same band `[0.1788, 0.4215)` has only `11` Wake seconds, `40` non-Wake positives, and **`254` non-Wake negatives** (`13.6%` non-Wake precision), causing `+254` extra false positives and a `-0.0653` F1 crash.
   - **Crucial contrast:** On every fold where the calibration threshold stayed unchanged (all 3 V1 folds and 8/10 LONO folds `[0, 1, 2, 5, 6, 7, 8, 9]`), post-threshold Wake masking produced **zero regressions** and gained up to `+0.0452` on LONO night 5 and `+0.0304` on V1 night 7.

3. **Exact PR thresholding without Wake masking (`C_exact_pr_pointwise`) reaches the highest pooled LONO F1 (`0.79140`, `+0.00437` vs C; V1 `0.73624`, `+0.00847`), but improves only 4/10 LONO nights.**
   - Removing 201-quantile discretization recovered `+0.0272` on LONO night 0 and `+0.0159` on night 1 (where the coarse 0.5% quantile step missed the narrow ~2.8%-prevalence optimum), while causing minor calibration overfitting (`-0.0003` to `-0.0084`) on 6/10 nights.
   - `C_post_wake_gap1` preserved short-event recall (`81/190` LONO, `83/190` V1) and cut unmatched FA runs (`203 -> 192` LONO, `240 -> 220` V1) without the `min_dur = 3` recall loss from Approach 33, but inherited the same fold-3 threshold shift (`0.78340` LONO).

---

## 3. Audit, Provenance, and Decision

- **Independent audit (`reports/wake_postmask/audit.json`):** `PASS` (`max_metric_diff = 0.00e+00`, runtime `12.168 s`). Verified all 14 prediction CSVs (281,520 seconds each), exact raw targets, fold assignments, exact Candidate C and Approach 33 `C_wake_mask` reproduction (`0.00e+00` delta), calibration-only threshold replay, zero fit-night Wake positives, zero Wake predictions for all Wake-masked variants, and all 5 synthetic unit tests.
- **Runtime & resources:** `18.852 s` evaluation + `12.168 s` audit, strictly 2 CPU threads (`OMP_NUM_THREADS=2`), zero GPU usage, zero fit warnings. Full per-second prediction CSVs remain git-ignored in `artifacts/wake_postmask/`.
- **Decision:** **Not promoted; ZERO Kaggle submissions.** Primary `C_post_wake_mask` failed the LONO improvement and `>= 7/10` consistency gates. Candidate C (`0.75953` public F1, 2026-12-12) remains the public reference. Live Kaggle verification was blocked (`kaggle` CLI absent, `~/.kaggle/` absent, leaderboard HTTP 404, submissions API HTTP 401); current rank, submission history, quota, and reset remain unverified. Target `0.81` remains unmeasured.
- **Next hypothesis (untested):**
  1. Preregister **zero-recalibration test-time-only Wake masking** (select threshold $t^*$ on unmasked calibration scores exactly as `C_pointwise`, then apply `(score >= t*) & (stage != Wake)` at inference time only), which eliminates the calibration threshold-shift artifact by construction while preserving Wake-false-positive removal.
  2. Train neural models on `enriched_v1` with **BCE + Soft-Dice loss** (via HubIA DGX) to sharpen event boundaries directly without sacrificing ≤5 s short-event recall.
