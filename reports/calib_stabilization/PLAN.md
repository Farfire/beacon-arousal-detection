# Approach 40 Preregistration — Calibration Threshold Stabilization & Temperature-Calibrated Fusion on the 5-Seed Onset-Contrast Neural Ensemble

**Date:** 2026-12-25
**Branch:** `experiment/2026-12-25-calib-stabilization`
**Protocols:** Unchanged V1 (`configs/cv.json`, SHA-256 `9d5825f10315fc6dee6042eec354459c468b4706ac883f555a2a476ab05e0c15`, 60,000 sampled fit seconds per fold) and unchanged LONO (`configs/lono_v1.json`, SHA-256 `163cff86b5f7c4dfaf22414a2e90223746d10cb71a43ff3364efd157ec74198d`, all fit seconds per fold).
**Compute environment:** Local MacBook M1 Pro (CPU only, strictly 2 CPU threads via `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`; zero model retraining, zero external downloads). Live Kaggle CLI/credentials remain unavailable (`kaggle` absent, `~/.kaggle/` absent, leaderboard HTTP 404, submissions API HTTP 401), so **zero** Kaggle submissions will be made in this run.

## 1. Primary Sources & Motivation

1. **Lipton, Z. C., Elkan, C., & Naryanaswamy, B. (2014).** *Optimal Thresholding of Classifiers to Maximize F1 Measure.* ECML-PKDD 2014 (`https://arxiv.org/abs/1402.1892`, accessed 2026-12-25, arXiv non-exclusive license).
   - *Motivated idea:* Theorem 1 shows that for calibrated posterior probabilities $p(y=1 \mid x)$, the Bayes-optimal F1 threshold satisfies $t^* = F_1^* / 2$, and maximizing **plug-in expected F1** computed from calibrated probabilities yields a smooth, unimodal, low-variance objective compared to empirical label-count F1 on 1–2 calibration nights.
2. **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).** *On Calibration of Modern Neural Networks.* ICML 2017 (`https://arxiv.org/abs/1706.04599`, accessed 2026-12-25, arXiv non-exclusive license).
   - *Motivated idea:* Per-architecture scalar temperature scaling fitted strictly on calibration NLL aligns systematically overconfident `TCN_onset15` ($T \approx 1.70$) and `BiGRU` ($T \approx 1.13$) with systematically underconfident `1D U-Net` ($T \approx 0.83$) onto a common posterior probability scale before probability averaging and plug-in expected-F1 thresholding.
3. **Efron, B., & Tibshirani, R. J. (1993).** *An Introduction to the Bootstrap.* Chapman & Hall/CRC (methodology reference, ISBN 978-0412042317).
   - *Motivated idea:* On 1–2 calibration nights (~28k–56k seconds, ~80–170 arousal events), empirical F1 over the 201-quantile grid has finite-sample variance; contiguous 5-minute (`300 s`) block-bootstrapping (`B = 200` replicates) on the calibration night(s) averages out isolated empirical bumps while preserving temporal event dependence.
4. **Berry, R. B., Budhiraja, R., Gottlieb, D. J., Gozal, D., Iber, C., Kapur, V. K., Marcus, C. L., Mehra, R., Parthasarathy, S., Quan, S. F., Redline, S., Strohl, K. P., Davidson Ward, S. L., & Tangredi, M. M. (2012).** *Rules for Scoring Respiratory Events in Sleep: Update of the 2007 AASM Manual for the Scoring of Sleep and Associated Events.* *Journal of Clinical Sleep Medicine*, 8(5), 597–619 (`https://pmc.ncbi.nlm.nih.gov/articles/PMC3459210/`, accessed 2026-12-25, PMC open access).
   - *Motivated idea:* Zero-recalibration inference-only Wake masking `(score >= t*) & (stage != Wake)` enforces the AASM rule that cortical arousals occur out of sleep without inducing the masked-calibration threshold-shift artifact isolated in Approach 34.

## 2. Scientific Hypothesis

In Approach 39 (`experiment/2026-12-24-tcn-onset-5seed`, commit `345128c`), upgrading ONLY TCN inside Candidate C to 5-seed `TCN_onset15_s04` (`cin = 246`) lifted standalone TCN to `0.89194` LONO AP (`+0.02051` LONO F1, `8/10` nights improved, worst `-0.00915`) and pushed both `C_replace_tcn_onset15_5seed_infer_wake` (`0.80002` LONO / `0.74877` V1, AP `0.89139`) and `C_replace_tcn_both_onset_5seed_infer_wake` (`0.80225` LONO / `0.76519` V1, AP `0.89176`, `7/10` nights) past `0.80` LONO F1. However, the primary swap missed its strict per-night gate (`6/0/4`, worst `-0.03542` on Night 3) because LONO fold 3's raw 201-quantile argmax jumped sharply from `0.4215` down to `0.2329` on calibration nights `[4, 5]`.

**Hypothesis:** Replacing the brittle raw argmax over the 201-quantile empirical calibration-F1 curve with a **variance-reduced calibration-only threshold selector** — specifically contiguous 5-minute (`300 s`) block-bootstrap F1-curve averaging (`B = 200`, prespecified primary), 99%-plateau median thresholding, or per-architecture NLL temperature scaling paired with Lipton–Elkan plug-in expected-F1 thresholding — will eliminate fold-3-style calibration threshold jumps on the frozen 5-seed onset-contrast ensembles without peeking at held-out nights, passing the strict per-night consistency gate (`>= 7/10` LONO nights improved, worst night `>= -0.015`) while preserving or exceeding `0.80` LONO F1 and `+0.010` V1 F1.

## 3. Experimental Design & Strict Controls

- **Frozen verified inputs (zero retraining):**
  - Frozen 5-seed `BiGRU` (`GRU_C`), `TCN_base`, and `1D U-Net` (`UNet_C`) probability banks from `.git/worktree-archive/experiment--2026-12-11-fullnight-neural/reports/fullnight_neural/cache/followup/neural` (exact Approach 31/35/39 epoch selection on calibration nights).
  - Frozen 2-seed `TCN_onset15` (`s0, s1`, epoch 32) from `.git/worktree-archive/experiment--2026-12-20-onset-contrast-neural/artifacts/onset_contrast_neural/models`.
  - Frozen 3-seed `TCN_onset15` (`s2, s3, s4`, epoch 32) and 5-seed `TCN_onset5_15` (`s0..s4`, epoch 32) from `.git/worktree-archive/experiment--2026-12-24-tcn-onset-5seed/artifacts/tcn_onset_5seed/models`.
  - **Offline disclosure:** All underlying neural probability banks use offline full-night label-free `rankgauss` normalization and non-causal temporal receptive fields (identical to Approaches 31–39).
- **Base score combinations (unmasked during calibration; zero-recalibration inference-only Wake mask `(score >= t*) & (stage != Wake)` at inference):**
  - **Base A (`onset15`):** `1/3 * GRU_C + 1/3 * TCN_onset15_s04 + 1/3 * UNet_C`
  - **Base B (`both`):** `1/3 * GRU_C + 1/6 * TCN_onset15_s04 + 1/6 * TCN_onset5_15_s04 + 1/3 * UNet_C`
  - **Temperature-calibrated Base A (`onset15_temp`) & Base B (`both_temp`):** Fit scalar NLL temperature $T_m \in [0.25, 5.0]$ independently per component model on each fold's calibration night(s) only, transform $\tilde{p}_m = \sigma(\text{logit}(p_m) / T_m)$, then average with the exact same fixed weights (`1/3, 1/3, 1/3` for Base A; `1/3, 1/6, 1/6, 1/3` for Base B).
- **Calibration-only threshold selectors (all evaluated on the exact shared unmasked 201-quantile grid `cands = unique(quantile(cal_score, linspace(0, 1, 201)))` with `>=` decision rule):**
  1. `raw201`: Standard shared argmax of empirical calibration F1 over `cands` (first-max tie-breaking).
  2. `blockboot`: Split each calibration night into contiguous non-overlapping 300-second (5-minute) blocks (retaining any trailing remainder block as its own block). Draw `B = 200` deterministic bootstrap replicates (NumPy `default_rng(42 + fold_id)`), sampling `N_blocks` blocks with replacement across the fold's calibration blocks. For each replicate, compute empirical F1 across `cands` (using precomputed per-block TP/PP histograms over `cands` for exact vectorized speed), average the 200 F1 curves elementwise over `cands`, and pick `cands[argmax(mean_f1_curve)]`.
  3. `plateau99`: Compute empirical calibration F1 `f` over `cands`, let `f_max = max(f)`, select the plateau set `P = {c in cands : f(c) >= 0.99 * f_max}`, and choose `float(np.median(P))`.
  4. `plugin_ef1` (for temperature-calibrated ensembles only): Using calibrated probabilities $\hat{p}_i$ on the calibration night(s), compute expected $\text{TP}(t) = \sum_{\hat{p}_i \ge t} \hat{p}_i$, expected $\text{PP}(t) = \sum_{\hat{p}_i \ge t} 1$, expected $\text{P} = \sum_i \hat{p}_i$, and $\widehat{\text{EF1}}(t) = 2\,\text{TP}(t) / (\text{PP}(t) + \text{P})$ over `cands`, selecting `cands[argmax(EF1)]`.

## 4. Matched Controls & Preregistered Candidates (12 Variants)

### Frozen Controls (must reproduce prior runs to `0.00e+00` delta)
1. `C_infer_wake_mask` — Approach 35 lead control (expected `0.73348` V1 / `0.79443` LONO)
2. `A39_onset15_201_infer_wake` — Approach 39 primary control (`raw201` on Base A, expected `0.74877` V1 / `0.80002` LONO)
3. `A39_both_201_infer_wake` — Approach 39 top diagnostic control (`raw201` on Base B, expected `0.76519` V1 / `0.80225` LONO)

### New Stabilization Variants on Base A (`onset15` swap)
4. **`A40_onset15_blockboot_infer_wake` (PRESPECIFIED PRIMARY)** — `blockboot` (`300 s`, `B = 200`) on Base A + infer Wake mask
5. `A40_onset15_plateau99_infer_wake` — `plateau99` on Base A + infer Wake mask
6. `A40_onset15_temp_201_infer_wake` — per-architecture NLL temperature scaling (`onset15_temp`) + `raw201` + infer Wake mask
7. `A40_onset15_temp_plugin_infer_wake` — `onset15_temp` + Lipton–Elkan `plugin_ef1` + infer Wake mask
8. `A40_onset15_temp_blockboot_infer_wake` — `onset15_temp` + `blockboot` + infer Wake mask

### New Stabilization Variants on Base B (`both_onset` swap)
9. `A40_both_blockboot_infer_wake` — `blockboot` (`300 s`, `B = 200`) on Base B + infer Wake mask
10. `A40_both_plateau99_infer_wake` — `plateau99` on Base B + infer Wake mask
11. `A40_both_temp_plugin_infer_wake` — `both_temp` + Lipton–Elkan `plugin_ef1` + infer Wake mask
12. `A40_both_temp_blockboot_infer_wake` — `both_temp` + `blockboot` + infer Wake mask

## 5. Prespecified Primary Promotion Gate

`A40_onset15_blockboot_infer_wake` passes the primary gate if and only if, compared against `C_infer_wake_mask` (`0.73348` V1 / `0.79443` LONO):
- LONO pooled F1 improves by **$\ge +0.005$** (i.e., $\ge 0.79943$),
- V1 pooled F1 improves by **$\ge +0.010$** (i.e., $\ge 0.74348$),
- At least **7/10** LONO nights improve, with no single LONO night regressing by more than **`-0.015`**.

## 6. Independent Verification Plan

An independent audit script (`experiments/calib_stabilization_audit.py`) will verify:
1. Synthetic unit tests:
   - Vectorized block-bootstrap vs naive loop exactness (`< 1e-12`).
   - Plateau-99 median on a known bimodal/plateau curve.
   - Lipton–Elkan plug-in expected-F1 Theorem 1 check ($t^* \approx F_1^*/2$ on calibrated synthetic posteriors).
   - Temperature scaling NLL monotonicity ($\text{NLL}(T^*) \le \text{NLL}(1.0)$).
   - Zero Wake predictions on masked inference outputs.
2. Exact `0.00e+00` delta reproduction of all 3 frozen controls (`C_infer_wake_mask`, `A39_onset15_201_infer_wake`, `A39_both_201_infer_wake`).
3. Independent recomputation of pooled, per-fold, and per-night F1, precision, recall, and AP across all `281,520` labelled seconds for all 12 variants under both V1 and LONO, plus exact `>=` binary decisions and calibration-only threshold replay.
4. Protocol, source, and frozen archive SHA-256 provenance checks.
