# Approach 35 Preregistration: Zero-Recalibration Inference-Only Wake Masking and Calibration-Stabilized Exact PR Thresholding on Frozen Candidate C (2026-12-17)

## 1. Motivation and Primary Sources

Approach 34 (`experiment/2026-12-15-wake-postmask-calibration`, `d60f133`) falsified the 201-quantile grid-collapse hypothesis and isolated the true causal mechanism behind Wake-masking's LONO night-3 drop: removing `79` Wake false positives *during calibration* raised LONO fold-3 calibration-band precision from `35.5%` to `48.6%`, pulling the empirical threshold down from `0.4215` to `0.1788` and adding `+254` non-Wake false positives on night 3 (`-0.0653` F1). Conversely, on every fold where the calibration threshold stayed unchanged (3/3 V1 folds and 8/10 LONO folds), Wake masking had **zero regressions** and gained up to `+0.0452`. Separately, unmasked exact PR thresholding (`C_exact_pr_pointwise`) reached the highest pooled LONO F1 (`0.79140`, `+0.00437` vs C), but regressed slightly (`-0.0003` to `-0.0084`) on 6/10 LONO nights due to picking a jagged single-point empirical peak on 2 calibration nights.

Primary references (accessed 2026-12-17):
1. **Berry et al. (2012)**, *Rules for Scoring Respiratory Events in Sleep: Update of the 2007 AASM Manual for the Scoring of Sleep and Associated Events*, Journal of Clinical Sleep Medicine 8(5):597–619, DOI: `10.5664/jcsm.2172`, PMCID: `PMC3459210` (https://pmc.ncbi.nlm.nih.gov/articles/PMC3459210/; copyright AASM, read-only reference). Establishes that cortical arousals occur out of sleep stages (N1/N2/N3/REM), not scored Wake. Independently verified on every fit fold in Beacon: `0` positive arousal seconds during annotated Wake (`stage == 0`).
2. **Lipton, Elkan & Naryanaswamy (2014)**, *Thresholding Classifiers to Maximize F1 Score*, ECML-PKDD 2014 / arXiv:1402.1892 (https://arxiv.org/abs/1402.1892; arXiv license, read-only reference). Proves the optimal F1 threshold equals $F_1^*/2$ on calibrated probabilities and explains why censoring a high-false-positive negative stratum during small-sample empirical thresholding shifts $t^*$ downward.

## 2. Frozen Inputs and Evaluation Protocols

- **Frozen score banks:** Exact 5-seed Candidate C neural probability banks from Approach 31 (`experiment/2026-12-11-fullnight-neural`, `b5af0ef`, cached locally under `.worktrees/fullnight-neural/reports/fullnight_neural/cache/followup/neural`). Zero retraining, zero external downloads, strictly 2 CPU threads (`OMP_NUM_THREADS=2`).
- **Protocols (both unchanged):**
  - **V1:** `configs/cv.json` (3 folds, 1 calibration night/fold, 281,520 validation seconds).
  - **LONO:** `configs/lono_v1.json` (10 folds, 2 calibration nights/fold, 281,520 validation seconds).
- **Leakage and validity rules:** Epoch selection and threshold calibration use calibration nights strictly without Wake masking (unmasked calibration scores). Fit-night zero-positive Wake assertion is checked per fold on fit nights only. All scores are **exploratory development scores** on reused nights.

## 3. Preregistered Candidates (6 Total)

1. **`C_pointwise` (Matched Control):** Unmasked 201-quantile calibration grid, `>=` rule, first-max tie-break, no Wake mask. Must reproduce Candidate C (`0.72776` V1 / `0.78703` LONO) to `0.00e+00` delta.
2. **`C_infer_wake_mask` (Primary):** Select threshold $t^*$ on **unmasked** calibration scores via the exact shared 201-quantile grid (identical $t^*$ to `C_pointwise` on every fold), then apply `(score >= t*) & (stage != Wake)` at inference time only. Eliminates the masked-calibration threshold-shift artifact by construction.
3. **`C_exact_pr_infer_wake_mask` (Ablation 1):** Select threshold $t^*$ on **unmasked** calibration scores via exact PR F1 maximization over all unique calibration scores (identical $t^*$ to Approach 34's `C_exact_pr_pointwise`), then apply `(score >= t*) & (stage != Wake)` at inference time only.
4. **`C_infer_wake_gap1` (Ablation 2):** Same unmasked 201-quantile threshold $t^*$ as `C_pointwise`, apply `(score >= t*) & (stage != Wake)`, then close isolated 1-second non-Wake gaps (`1-0-1 -> 1-1-1` only when the middle second is non-Wake).
5. **`C_exact_pr_plateau_infer_wake` (Ablation 3):** On unmasked calibration scores, compute exact PR F1 for all unique calibration scores, take the median of all thresholds within `0.002` of peak calibration F1 (`cal_f1 >= max_cal_f1 - 0.002`), then apply `(score >= t*) & (stage != Wake)` at inference time only.
6. **`C_macro_cal_exact_pr_infer_wake` (Ablation 4):** On unmasked calibration nights, compute the exact PR F1-optimal threshold $t_i^*$ on each individual calibration night $i$ separately, set $t^* = \text{mean}_i(t_i^*)$ (equals `C_exact_pr_infer_wake_mask` on V1's 1-night calibration; equal-weights both nights on LONO), then apply `(score >= t*) & (stage != Wake)` at inference time only.

## 4. Decision Gates and Audit Plan

- **Primary success gate:** `C_infer_wake_mask` improves pooled F1 over `C_pointwise` on **both** V1 and LONO with **0/10 regressed nights** on both protocols.
- **Promotion / submission gate:** Local gains under `0.02` V1 or `0.005` LONO on reused nights remain exploratory (not auto-promoted). Furthermore, live Kaggle verification is currently blocked (`kaggle` CLI absent, `~/.kaggle/` absent, leaderboard HTTP 404, submissions API HTTP 401), so **ZERO Kaggle submissions** will be made in this run regardless of local score.
- **Independent audit (`experiments/infer_wake_mask_audit.py`):** Recomputes pooled/fold/night F1, precision, recall, and AP from saved per-second CSVs (281,520 rows each), verifies exact `0.00e+00` Candidate C control reproduction, verifies identical calibration thresholds between `C_pointwise` and `C_infer_wake_mask` (and `C_infer_wake_gap1`), asserts zero Wake predictions on all masked variants, asserts zero fit-night Wake positives, and runs 5 synthetic unit tests (including zero held-out leakage).
