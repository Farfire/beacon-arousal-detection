# Preregistered Plan: Post-Threshold Wake Gating and Calibration Grid Resolution on Frozen Candidate C Neural Scores (Approach 34)

**Date:** 2026-12-15 (Europe/Paris)  
**Branch:** `experiment/2026-12-15-wake-postmask-calibration`  
**Protocols:** `configs/cv.json` (V1, 3 whole-night folds, 1 calibration night/fold) and `configs/lono_v1.json` (LONO, 10 whole-night folds, 2 calibration nights/fold).  
**External downloads / retraining:** None. Uses the exact frozen 5-seed neural score banks from Candidate C (Approach 31, `experiment/2026-12-11-fullnight-neural`, commit `b5af0ef`, configs in `reports/fullnight_neural/final_configs.json`).

---

## 1. Primary Sources and Motivated Hypotheses

1. **Berry RB, Brooks R, Gamaldo CE, Harding SM, Marcus CL, Vaughn BV, Tangredi MM (2012).** *The AASM Manual for the Scoring of Sleep and Associated Events: Rules, Terminology and Technical Specifications, Version 2.0.* Darien, IL: American Academy of Sleep Medicine.  
   - Reference URL: https://pubmed.ncbi.nlm.nih.gov/23066376/ (accessed 2026-12-15; copyright AASM, read-only reference).  
   - **Motivated hypothesis:** Cortical arousals are scored only during sleep stages N1, N2, N3, or R (never Wake). In Beacon's 10 labelled nights, `0/7,899` positive arousal seconds occur during annotated Wake (`enriched_v1` column 121 == 1, hypnogram stage `'0'`). In Approach 33, zeroing Wake probabilities boosted threshold-free Average Precision (`+0.00574` V1, `+0.00549` LONO) and improved `8/10` LONO nights, **but** applying zeroing *before* computing the 201-quantile calibration grid collapsed ~40/201 grid points onto `0.0` (~20% Wake prevalence), coarsening the upper tail and triggering a `-0.0892` F1 threshold jump on LONO night 3. Applying Wake gating *after* computing the shared 201-quantile grid on the unmasked scores (or computing the grid strictly on non-Wake seconds) should eliminate the grid-collapse artifact and recover the Wake-gating gain across nights.

2. **Lipton ZC, Elkan C, Narayanaswamy B (2014).** *Optimal Thresholding of Classifiers to Maximize F1 Measure.* ECML-PKDD 2014; arXiv:1402.1892.  
   - Reference URL: https://arxiv.org/abs/1402.1892 (accessed 2026-12-15; arXiv non-exclusive distribution license).  
   - **Motivated hypothesis:** Under rare-event prevalence (~2.8% positive seconds in Beacon), the F1-optimal threshold lies deep in the upper tail of the score distribution. A uniform 201-quantile grid (`step = 0.005`) places only ~4–6 candidate thresholds across the entire 2%–4% predicted-positive regime. Comparing the shared 201-quantile grid against exact calibration-only F1 maximization over all unique calibration scores isolates how much threshold instability comes from quantile-grid discretization versus single/two-night calibration variance.

---

## 2. Frozen Inputs and Matched Controls

- **Score bank:** `.worktrees/fullnight-neural/reports/fullnight_neural/cache/followup/neural/` (git-ignored local cache from Approach 31).
- **Architectures (5 seeds each, seeds 0–4, 32-epoch schedule):**
  - `gru_rankgauss_L256_pwsqrt_d0.1`
  - `tcn_rankgauss_L256_pwsqrt_d0.1`
  - `unet_rankgauss_L2048_pwsqrt_d0.1`
- **Per-family epoch selection:** Identical to Candidate C (`fullnight_candidates.py`): for each fold and architecture, average the 5 seeds per checkpoint epoch (`e4, e8, e16, e32`) and select the single epoch maximizing calibration-night pooled F1 over the shared 201-quantile grid (`>=`, first-max tie-break).
- **Matched Control 1 (`C_pointwise`):** Exact frozen Candidate C. Must reproduce V1 pooled F1 `0.72776458...` and LONO pooled F1 `0.78703059...` (`0.00e+00` delta).
- **Matched Control 2 (`C_pre_wake_mask`):** Exact Approach 33 `C_wake_mask` (pre-grid Wake zeroing). Must reproduce V1 pooled F1 `0.73449...` and LONO pooled F1 `0.78077...` (`0.00e+00` delta).
- **Offline / latency disclosure:** Inherits Candidate C's whole-night label-free rank-Gauss normalization and bidirectional/overlapping window context. Wake gating uses the supplied expert hypnogram (allowed input per `RULES.md`). One-second gap closing (`C_post_wake_gap1`) adds ±1 s offline context.

---

## 3. Prespecified Candidates (Zero Outer-Validation Tuning)

All thresholds are chosen **strictly on each fold's calibration nights** (`>=` decision rule, first-max tie-break). Held-out validation labels are read only after decoding to compute metrics.

1. **`C_pointwise` (Control):** Exact frozen Candidate C (shared 201-quantile grid on unmasked scores).
2. **`C_pre_wake_mask` (Approach 33 Baseline):** Zero Wake scores before computing the shared 201-quantile grid (`np.where(stage == '0', 0.0, score)`).
3. **`C_post_wake_mask` (PRIMARY — exact shared 201-quantile grid):** Construct the shared 201-quantile grid on Candidate C's **unmasked** calibration scores (`np.unique(np.quantile(cs, np.linspace(0, 1, 201)))`). For each candidate threshold $t$, evaluate `(score >= t) & (stage != '0')` on calibration nights, pick $t^*$ maximizing calibration pooled F1 (first-max), and apply `(score >= t*) & (stage != '0')` on validation nights.
4. **`C_nonwake_grid_wake_mask` (Calibration-grid variant, disclosed):** Construct the 201-quantile grid strictly on non-Wake calibration seconds (`np.unique(np.quantile(cs[cal_stage != '0'], np.linspace(0, 1, 201)))`), then evaluate and apply `(score >= t) & (stage != '0')`.
5. **`C_exact_pr_pointwise` (Exact-grid variant, disclosed):** Maximize calibration pooled F1 over **all** unique calibration scores (no Wake mask), isolating 201-quantile discretization error at ~2.8% prevalence.
6. **`C_exact_pr_wake_mask` (Exact-grid + Wake mask variant, disclosed):** Maximize calibration pooled F1 over all unique non-Wake calibration scores, applying `(score >= t*) & (stage != '0')`.
7. **`C_post_wake_gap1` (Secondary — exact shared 201-quantile grid):** Same unmasked 201-quantile grid and post-threshold Wake mask as `C_post_wake_mask`, plus closing isolated 1-second gaps (`1-0-1 -> 1-1-1`) only where the middle second is non-Wake (`stage != '0'`), with **no** `min_dur = 3` removal (avoiding the short-event recall loss observed in Approach 33).

---

## 4. Decision, Audit, and Submission Gates

- **Success / promotion criteria:** Primary `C_post_wake_mask` must improve pooled F1 over `C_pointwise` on **both** V1 and LONO, improve at least `7/10` nights under LONO without severe single-night regressions, and eliminate the night-3 threshold collapse seen in `C_pre_wake_mask`. Per Approach 31's calibration-variance finding, V1 differences below ~0.02 F1 are noisy; LONO consistency across nights is decisive.
- **Audit requirements:** Independent script (`experiments/wake_postmask_audit.py`) must verify all 14 prediction CSVs (281,520 seconds each), exact Candidate C and Approach 33 `C_wake_mask` reproduction (`0.00e+00` delta), calibration-only threshold replay on every fold, zero fit-night Wake positives on every fold, and synthetic unit tests (unmasked grid preservation, non-Wake grid exclusion, exact PR brute-force equivalence, non-Wake gap-1 closure, zero held-out leakage).
- **Submission gate:** Live Kaggle access is blocked in this unattended environment (`kaggle` CLI absent, `~/.kaggle/` absent, leaderboard HTTP 404, submissions API HTTP 401). Therefore **ZERO Kaggle submissions** will be made this run regardless of local score.
