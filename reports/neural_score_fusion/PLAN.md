# Approach 36 Plan — Calibration-Only Neural Score Fusion, Multi-Checkpoint Ensembling & Light Temporal Smoothing on Frozen Candidate C

**Date:** 2026-12-18  
**Branch:** `experiment/2026-12-18-neural-score-fusion`  
**Protocols:** Unchanged V1 (`configs/cv.json`) and LONO (`configs/lono_v1.json`), all 281,520 labelled seconds across 10 training nights.  
**Compute:** Strictly 2 CPU threads (`OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`), zero neural retraining, zero external downloads.

## 1. Motivation & Primary Sources

Approach 35 (`experiment/2026-12-17-infer-wake-mask`) established that zero-recalibration inference-only Wake masking (`C_infer_wake_mask`) lifts frozen 5-seed Candidate C from `0.78703` to `0.79443` LONO (`+0.00740`, 8/10 improved, 0/10 regressed) and `0.72776` to `0.73348` V1 (`+0.00571`, 6/10 improved, 0/10 regressed), while unmasked exact-PR thresholding + inference-only Wake masking (`C_exact_pr_infer_wake_mask`) reached `0.79848` LONO (`+0.01145`). Candidate C itself forms its ensemble via a raw unweighted arithmetic average of `e32` probabilities from three distinct architectures (BiGRU, dilated TCN, 1D U-Net; 5 seeds each).

Because HubIA DGX SSH authentication is currently blocked (`Permission denied`), this run tests strictly calibration-only score-level fusion, zero-cost multi-checkpoint ensembling, and light continuous probability smoothing on the exact frozen Candidate C score banks (`followup/neural/`):

| Source | Exact URL / DOI | Access Date | License / Rights | Hypothesis Motivated |
|---|---|---|---|---|
| Guo, Pleiss, Sun & Weinberger (2017), *On Calibration of Modern Neural Networks*, ICML 2017 | https://arxiv.org/abs/1706.04599 | 2026-12-18 | arXiv non-exclusive license | Per-architecture scalar temperature scaling ($T_m > 0$) fitted by minimizing calibration-set binary NLL aligns overconfidence differences across BiGRU, TCN, and U-Net before equal averaging (`C_temp_scaled_infer_wake`), without altering per-architecture ranking. |
| Kittler, Hatef, Duin & Matas (1998), *On Combining Classifiers*, IEEE TPAMI 20(3):226–239 | https://doi.org/10.1109/34.667881 | 2026-12-18 | IEEE copyright (read-only citation) | Contrasts the sum rule (arithmetic probability mean, Candidate C) against the product/log-odds rule (`C_logit_mean_infer_wake`) across three matched `pwsqrt`-trained neural architectures to test whether log-odds fusion suppresses single-architecture false alarms (e.g., TCN spikes). |
| Huang et al. (2017), *Snapshot Ensembles: Train 1, Get M for Free*, ICLR 2017 | https://arxiv.org/abs/1704.00109 | 2026-12-18 | arXiv non-exclusive license | Zero-cost multi-checkpoint ensembling (`C_ckpt_e16_e32_infer_wake`) averaging the already-saved `e16` and `e32` checkpoints across all 5 seeds × 3 architectures reduces late-epoch variance without extra training. |
| Berry et al. (2012), *Rules for Scoring Respiratory Events in Sleep: Update of the 2007 AASM Manual*, JCSM 8(5):597–619 | https://pmc.ncbi.nlm.nih.gov/articles/PMC3459210/ | 2026-12-18 | PubMed Central open access | Motivates both inference-only Wake exclusion (`stage != Wake`, verified 0 arousal seconds in Wake across all fit nights) and light continuous probability smoothing (`3 s` / `5 s`) matched to the 3-second minimum AASM arousal duration to damp 1 s spikes without hard-deleting short arousals (unlike Approach 33's `min_dur=3` hysteresis). |
| Lipton, Elkan & Naryanaswamy (2014), *Optimal Thresholding of Classifiers to Maximize F1 Measure*, ECML-PKDD 2014 | https://arxiv.org/abs/1402.1892 | 2026-12-18 | arXiv non-exclusive license | Motivates unmasked exact calibration-only PR thresholding (`C_temp_scaled_exact_pr_infer_wake`) as a direct companion diagnostic to Approach 35's `C_exact_pr_infer_wake_mask`. |

## 2. Frozen Inputs & Offline Exceptions

- **Inputs:** Exact frozen 5-seed (`s0..s4`) per-architecture probability banks from `.worktrees/fullnight-neural/reports/fullnight_neural/cache/followup/neural/{v1,lono}_fold{k}/` for the three `final_configs.json` architectures (`gru_rankgauss_L256_pwsqrt_d0.1`, `tcn_rankgauss_L256_pwsqrt_d0.1`, `unet_rankgauss_L2048_pwsqrt_d0.1`).
- **Offline / latency disclosure:** Candidate C's frozen neural probabilities already use per-night label-free rank-Gauss normalization and non-causal full-night windows. Variants `C_smooth3_*` and `C_smooth5_*` apply symmetric reflect-padded 1D convolution within each night independently (±1 s and ±2 s additional offline context, strictly label-free).
- **Zero leakage:** Every temperature parameter $T_m \in [0.25, 5.0]$ and every decision threshold $t^*$ is fitted strictly on each fold's **unmasked calibration nights** only. Held-out validation labels are never read during temperature fitting or threshold selection. Zero-positive Wake in fit nights is asserted per fold before applying inference-only Wake masking (`(score >= t*) & (stage != Wake)`).

## 3. Preregistered Variants (9 Total)

### Matched Controls (must reproduce prior runs to `0.00e+00` delta)
1. **`C_pointwise`** — Equal probability mean of `e32` across BiGRU, TCN, U-Net (5 seeds each); unmasked 201-quantile calibration threshold (`>=`, first-max tie break); no Wake mask. Expected: `0.72776` V1 / `0.78703` LONO.
2. **`C_infer_wake_mask`** — Exact same unmasked 201-quantile threshold as `C_pointwise` + inference-only Wake mask (`stage != Wake`). Expected: `0.73348` V1 / `0.79443` LONO.

### Preregistered Candidates (all use unmasked calibration thresholding + inference-only Wake mask)
3. **`C_temp_scaled_infer_wake`** *(Prespecified Primary)* — Per-architecture scalar temperature $T_m \in [0.25, 5.0]$ fitted on each fold's unmasked calibration nights by minimizing binary NLL on clamped logits ($\text{clip}(p, 10^{-6}, 1-10^{-6})$) using deterministic bounded Brent optimization (`scipy.optimize.minimize_scalar`), then equal probability average of temperature-scaled probabilities, unmasked 201-quantile threshold + inference-only Wake mask.
4. **`C_logit_mean_infer_wake`** — Equal average of unstandardized clamped logits $\frac{1}{3}\sum_m \text{logit}(\text{clip}(p_m, 10^{-6}, 1-10^{-6}))$, mapped back via $\sigma(\cdot)$, unmasked 201-quantile threshold + inference-only Wake mask.
5. **`C_smooth3_infer_wake`** — Candidate C `e32` probabilities convolved per night with reflect-padded 3-second triangular kernel `[0.25, 0.50, 0.25]`, unmasked 201-quantile threshold + inference-only Wake mask.
6. **`C_smooth5_infer_wake`** — Candidate C `e32` probabilities convolved per night with reflect-padded 5-second kernel `[0.10, 0.20, 0.40, 0.20, 0.10]`, unmasked 201-quantile threshold + inference-only Wake mask.
7. **`C_ckpt_e16_e32_infer_wake`** — Equal average of `e16` and `e32` checkpoints (`0.5 * p_e16 + 0.5 * p_e32`) across all 5 seeds × 3 architectures, unmasked 201-quantile threshold + inference-only Wake mask.
8. **`C_temp_smooth3_infer_wake`** — Calibration-only per-architecture temperature-scaled fusion followed by reflect-padded 3-second `[0.25, 0.50, 0.25]` smoothing, unmasked 201-quantile threshold + inference-only Wake mask.
9. **`C_temp_scaled_exact_pr_infer_wake`** *(Secondary Exact-PR Diagnostic)* — Same calibration-only temperature-scaled fusion as Primary, paired with unmasked exact calibration-only PR thresholding + inference-only Wake mask (directly comparable to Approach 35's `C_exact_pr_infer_wake_mask` at `0.79848` LONO / `0.74159` V1).

## 4. Success Criteria, Audit & Non-Promotion

- **Evaluation:** Pooled F1, precision, recall, threshold-free AP, per-fold and per-night F1, plus event-level diagnostics (≤5 s short-event misses out of 190, unmatched false-alarm runs, and overlap over-predicted negative seconds) across all 281,520 seconds under both V1 and LONO.
- **Primary decision gate:** `C_temp_scaled_infer_wake` is considered a meaningful local improvement over `C_infer_wake_mask` only if it improves pooled F1 on **both** V1 and LONO, improves or ties at least **7/10** LONO nights with no night regressing by `> 0.01`, and does not increase ≤5 s short-event misses.
- **Independent audit:** `experiments/neural_score_fusion_audit.py` will independently verify all 18 saved prediction CSVs (9 variants × 2 protocols, 281,520 rows each), raw labels, fold splits, exact control reproduction (`0.00e+00`), calibration-only NLL temperature optimality, calibration-only threshold replay, zero Wake predictions on masked variants, and 5 synthetic unit tests.
- **Submissions:** ZERO Kaggle submissions (live Kaggle verification blocked: `kaggle` CLI absent, `~/.kaggle/` absent, leaderboard HTTP 404, submissions API HTTP 401). No automatic promotion; all scores are exploratory development scores on reused nights.
