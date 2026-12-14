# Preregistered Plan: Structured Temporal Decoding and AASM-Constrained Postprocessing on Frozen Candidate C Neural Scores (Approach 33)

**Date:** 2026-12-14 (Europe/Paris)  
**Branch:** `experiment/2026-12-14-neural-decoding`  
**Protocols:** `configs/cv.json` (V1, 3 whole-night folds, 1 calibration night/fold) and `configs/lono_v1.json` (LONO, 10 whole-night folds, 2 calibration nights/fold).  
**External downloads / retraining:** None. Uses the exact frozen 5-seed neural score banks from Candidate C (Approach 31, `experiment/2026-12-11-fullnight-neural`, commit `b5af0ef`, configs in `reports/fullnight_neural/final_configs.json`).

---

## 1. Primary Sources and Motivated Hypotheses

1. **Berry RB, Brooks R, Gamaldo CE, Harding SM, Marcus CL, Vaughn BV, Tangredi MM (2012).** *The AASM Manual for the Scoring of Sleep and Associated Events: Rules, Terminology and Technical Specifications, Version 2.0.* Darien, IL: American Academy of Sleep Medicine.  
   - Reference URL: https://pubmed.ncbi.nlm.nih.gov/23066376/ (summary / AASM 2.0 update, accessed 2026-12-14; copyright AASM, read-only reference).  
   - **Motivated hypothesis:** Cortical arousals are scored only during sleep stages N1, N2, N3, or R (never Wake) and must last **at least 3 seconds**. In Beacon's 10 labelled nights, all 868 annotated events last 3–23 s (median 8 s) and 0/7,899 positive seconds occur during annotated Wake. Pointwise thresholding of Candidate C probabilities can emit 1–2 s isolated spikes and wake-stage false positives; enforcing AASM minimum duration (≥ 3 s) and sleep-only gating should reduce false-alarm runs without discarding true arousals.

2. **Brink-Kjær A, Olesen AN, Peppard PE, Stone KL, Jennum P, Mignot E, Sorensen HBD (2020).** *Automatic detection of cortical arousals in sleep and their contribution to daytime sleepiness.* *Clinical Neurophysiology*, 131(6):1187–1203.  
   - DOI: https://doi.org/10.1016/j.clinph.2020.02.027 · Preprint: https://arxiv.org/abs/1906.01700 (accessed 2026-12-14; accepted manuscript CC BY-NC-ND, arXiv non-exclusive distribution license).  
   - **Motivated hypothesis:** Frame-level neural arousal probabilities fluctuate around event boundaries and transient artifacts. Dual-threshold hysteresis (seed-and-grow: require a peak ≥ $t_{\text{high}}$ to trigger an event, then grow contiguous seconds ≥ $t_{\text{low}} = \alpha \cdot t_{\text{high}}$) combined with minimum-duration filtering aligns continuous neural scores with discrete arousal boundaries, reducing unmatched false-alarm runs and boundary over-prediction (Candidate C currently has 190 unmatched false-alarm runs and 741 over-predicted boundary seconds inside overlapping runs under LONO).

---

## 2. Frozen Inputs and Matched Control

- **Score bank:** `.worktrees/fullnight-neural/reports/fullnight_neural/cache/followup/neural/` (git-ignored local cache from Approach 31).
- **Architectures (5 seeds each, seeds 0–4, 32-epoch schedule):**
  - `gru_rankgauss_L256_pwsqrt_d0.1`
  - `tcn_rankgauss_L256_pwsqrt_d0.1`
  - `unet_rankgauss_L2048_pwsqrt_d0.1`
- **Per-family epoch selection:** Identical to Candidate C (`fullnight_candidates.py`): for each fold and each architecture, average the 5 seeds per checkpoint epoch (`e4, e8, e16, e32`) and select the single epoch maximizing calibration-night pooled F1 over the shared 201-quantile grid (`>=`, first max tie-break).
- **Matched Control (`C_pointwise`):** Equal probability average $p = (p_{\text{gru}} + p_{\text{tcn}} + p_{\text{unet}}) / 3$, single threshold $t$ chosen on calibration nights via the shared 201-quantile grid (`>=`, first max). Must reproduce Candidate C exactly: V1 pooled F1 `0.72776458...`, LONO pooled F1 `0.78703059...` (`0.0` float delta).
- **Offline / latency disclosure:** Inherits Candidate C's whole-night label-free rank-Gauss normalization and bidirectional/overlapping window context. Smoothing adds ±1 s offline context; hysteresis and morphological filtering operate over full-night predicted runs without any held-out labels.

---

## 3. Prespecified Candidates (Zero Outer-Validation Tuning)

All thresholds and decoder parameters are chosen **strictly on each fold's calibration nights** using the shared 201-quantile grid on the candidate's score array (`>=` convention). Held-out validation labels are read only after decoding to compute metrics.

1. **`C_pointwise` (Control):** Exact frozen Candidate C.
2. **`C_wake_mask`:** Set $p[t] = 0$ where annotated sleep stage is Wake (`enriched_v1` column 121 == 1, i.e., hypnogram code `'0'`, verified to have 0 positive seconds on every fold's fit nights). Calibrate threshold $t$ on masked calibration scores.
3. **`C_smooth3`:** Centered 3-second uniform moving average (edge-replicated) of Candidate C's ensemble probabilities, then calibration-only 201-quantile threshold $t$.
4. **`C_aasm_morph`:** For each candidate threshold $t$ on the calibration 201-quantile grid, form binary mask $p \ge t$, close 1-second gaps (`0` surrounded by `1`s on both sides), then remove contiguous runs of length $< 3$ s. Select $t$ maximizing calibration pooled F1 (ties: first max).
5. **`C_hysteresis_aasm` (PRIMARY):** Dual-threshold hysteresis (seed-and-grow) with AASM minimum duration $\ge 3$ s. For each $(t_{\text{high}}, \alpha)$ with $t_{\text{high}}$ on the shared 201-quantile calibration grid and $\alpha \in \{1.00, 0.85, 0.75, 0.65\}$ ($t_{\text{low}} = \alpha \cdot t_{\text{high}}$): keep every contiguous run of $p \ge t_{\text{low}}$ that contains at least one second with $p \ge t_{\text{high}}$ and has length $\ge 3$ s. Select $(t_{\text{high}}, \alpha)$ maximizing calibration pooled F1 (tie-break: highest $\alpha$ first, then first grid index).
6. **`C_smooth3_hysteresis`:** Apply centered 3-second moving average first, then the exact same calibration-selected `(t_high, alpha)` hysteresis + `min_dur = 3` rule.
7. **`C_wake_hysteresis`:** Apply Wake masking (`stage == '0'` -> 0) first, then the exact same calibration-selected `(t_high, alpha)` hysteresis + `min_dur = 3` rule.
8. **`C_logit_hysteresis`:** Combine the 3 frozen neural families in log-odds space via clipped equal logit mean $\sigma(\frac{1}{3}\sum_m \operatorname{logit}(\operatorname{clip}(p_m, 10^{-6}, 1-10^{-6})))$, then apply the exact same calibration-selected `(t_high, alpha)` hysteresis + `min_dur = 3` rule.

---

## 4. Decision, Audit, and Submission Gates

- **Success / promotion criteria:** Primary `C_hysteresis_aasm` must improve pooled F1 on **both** V1 and LONO, improve at least 7/10 nights under LONO without severe single-night regressions, and reduce unmatched false-alarm runs or boundary over-prediction. Remember Approach 31's noise floor: single-calibration-night V1 differences below ~0.02 F1 are noisy, so LONO consistency across nights is decisive.
- **Audit requirements:** Independent script (`experiments/neural_decoding_audit.py`) must verify all 281,520 labelled seconds, exact Candidate C reproduction, calibration-only parameter replay, wake-stage zero-positive assertion on fit nights, and synthetic unit tests for hysteresis, gap closing, minimum-duration filtering, smoothing, and zero held-out leakage.
- **Submission gate:** Live Kaggle access is blocked in this unattended environment (`kaggle` CLI absent, `~/.kaggle/` absent, leaderboard HTTP 404, submissions API HTTP 401). Therefore **ZERO Kaggle submissions** will be made this run regardless of local score. No final test CSV will be uploaded; any promising local result is logged cleanly for review.
