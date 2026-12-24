# Approach 39 Preregistration — 5-Seed TCN-Only Onset-Contrast Upgrade (`enriched_onset15`) and Multi-Window (`past-5s + past-15s`) Ablation

**Date:** 2026-12-24
**Branch:** `experiment/2026-12-24-tcn-onset-5seed`
**Protocols:** Unchanged V1 (`configs/cv.json`, SHA-256 `9d5825f10315fc6dee6042eec354459c468b4706ac883f555a2a476ab05e0c15`, 60,000 sampled fit seconds per fold) and unchanged LONO (`configs/lono_v1.json`, SHA-256 `163cff86b5f7c4dfaf22414a2e90223746d10cb71a43ff3364efd157ec74198d`, all fit seconds per fold).
**Compute environment:** Local MacBook M1 Pro (PyTorch 2.14.1 MPS backend, CPU threads strictly capped at 2 via `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `torch.set_num_threads(2)`). Live Kaggle CLI/credentials remain unavailable (`kaggle` absent, `~/.kaggle/` absent, leaderboard HTTP 404, submissions API HTTP 401), so **zero** Kaggle submissions will be made in this run.

## 1. Primary Sources & Motivation

1. **Berry, R. B., Budhiraja, R., Gottlieb, D. J., Gozal, D., Iber, C., Kapur, V. K., Marcus, C. L., Mehra, R., Parthasarathy, S., Quan, S. F., Redline, S., Strohl, K. P., Davidson Ward, S. L., & Tangredi, M. M. (2012).** *Rules for Scoring Respiratory Events in Sleep: Update of the 2007 AASM Manual for the Scoring of Sleep and Associated Events.* *Journal of Clinical Sleep Medicine*, 8(5), 597–619 (`https://pmc.ncbi.nlm.nih.gov/articles/PMC3459210/`, accessed 2026-12-24, publisher copyright / PMC open access).
   - *Motivated idea:* AASM v2.0 defines an EEG arousal as an abrupt shift lasting $\ge 3\text{ s}$ preceded by $\ge 10\text{ s}$ of stable sleep (plus $\ge 1\text{ s}$ concurrent chin EMG increase in REM). Contrasting each second against both a **15 s** stable-sleep baseline and a **5 s** immediate transition baseline directly targets both the 10–15 s stability criterion and rapid $\le 5\text{ s}$ micro-arousal onsets.
2. **Plešinger, F., Nejedlý, P., Viscor, I., Halámek, J., & Jurák, P. (2018).** *Automated Sleep Arousal Detection Based on EEG Envelograms.* *Computing in Cardiology (CinC) 2018*, Vol. 45 (`https://www.cinc.org/archives/2018/pdf/CinC2018-043.pdf`, accessed 2026-12-24, CC BY 4.0 via PhysioNet/CinC).
   - *Motivated idea:* Multi-scale floating-baseline envelope contrasts isolate brief transient arousals from slower stage drift and post-arousal recovery.
3. **Brink-Kjær, A., Olesen, A. N., Peppard, P. E., Stone, K. L., Jennum, P., Mignot, E., & Sorensen, H. B. D. (2020).** *Automatic detection of cortical arousals in sleep and their contribution to daytime sleepiness.* *Clinical Neurophysiology*, 131(6), 1187–1203; preprint arXiv:1906.01700 (`https://arxiv.org/abs/1906.01700`, accessed 2026-12-24, arXiv non-exclusive license; DOI `10.1016/j.clinph.2020.02.027`).
   - *Motivated idea:* Combining local spectral/EMG shift features with dilated temporal receptive fields improves full-night 1 Hz arousal detection.

## 2. Scientific Hypothesis

Approach 38 (`experiment/2026-12-20-onset-contrast-neural`, commit `e59afa4`) revealed a sharp architecture divergence when appending 120 strictly causal pre-`rankgauss` past-15 s onset contrasts (`cin = 246`) under exact Candidate C `BCE(pos_weight=sqrt(neg/pos))`:
- **TCN (`191k` params, `L=256`)** jumped **`+0.02614` V1** (`0.72694 -> 0.75308`) and **`+0.01984` LONO** (`0.77430 -> 0.79414`, `7/10` nights improved, worst `-0.01251`) with only 2 seeds (`s0, s1`).
- **1D U-Net (`2.66M` params, `L=2048, B=8`)** regressed on LONO (`0.77421 -> 0.76466`, `-0.00955` F1, AP `-0.02770`, night 6 `-0.07002`), causing Approach 38's primary ensemble to miss its strict per-night consistency gate (`6/0/4` vs `>= 7/10`, worst `-0.01672`).

**Hypothesis:**
1. **Primary (5-seed TCN-only architectural swap):** Completing `TCN_onset15` to **5 seeds (`s0..s4`)** — reusing verified archived Approach 38 seeds `s0, s1` and training matched seeds `s2, s3, s4` (`39` new fits) — and replacing **ONLY** the baseline 126-channel `TCN` inside Candidate C while keeping the stronger 126-channel 5-seed `BiGRU` and 5-seed `1D U-Net`, paired with zero-recalibration inference-only Wake masking (`C_replace_tcn_onset15_5seed_infer_wake`), will eliminate `UNet_onset15`'s regression, surpass `0.80` LONO pooled F1 with strong per-night consistency (`>= 7/10` nights improved, worst night `>= -0.015`), and improve V1 pooled F1 cleanly.
2. **Secondary (multi-window `past-5s + past-15s` TCN ablation):** Appending BOTH strictly causal pre-`rankgauss` **past-5 s** and **past-15 s** onset contrasts (`cin = 366`, 5 seeds `s0..s4`, `65` fits) to `TCN` (`TCN_onset5_15_s04`, `198,273` params) will test whether short-window (5 s) transition contrast further reduces $\le 5\text{ s}$ short-event misses or improves discrimination over `TCN_onset15_s04` alone.

## 3. Experimental Design & Strict Controls

- **Inputs & normalization (label-free per night):**
  - `enriched_onset15` (`cin = 246`): `[rankgauss(M_t), rankgauss(delta_15(M_t)), stage_onehot_6]` where
    $$\Delta^{(w)}_t = M_t - \frac{1}{w}\sum_{k=1}^{w} M_{\max(0,\, t-k)}.$$
  - `enriched_onset5_15` (`cin = 366`): `[rankgauss(M_t), rankgauss(delta_5(M_t)), rankgauss(delta_15(M_t)), stage_onehot_6]`.
  - **Offline disclosure:** Both onset contrasts $\Delta^{(5)}_t$ and $\Delta^{(15)}_t$ are strictly causal and label-free; per-night `rankgauss` normalization and the non-causal `TCN` receptive field remain offline full-night operations (identical to Approach 31 / Candidate C and Approach 38).
- **Architecture, loss, schedule & seeds (exact Candidate C / Approach 38 match):**
  - `TCN` (`L=256`, `w=64`, 7 residual dilated blocks with dilations `1, 2, 4, 8, 16, 32, 64`, per-timestep `LayerNorm`, `GELU`, `dropout=0.1`, `weight_decay=1e-2`).
  - Masked `BCEWithLogitsLoss(pos_weight=sqrt(neg/pos))` with `neg, pos` computed strictly on each fold's masked fit-night labels.
  - `AdamW(lr=1e-3, weight_decay=1e-2)`, `OneCycleLR(max_lr=1e-3, pct_start=0.1)`, grad-clip `1.0`, `TOKENS_PER_BATCH=16384`, `32` epochs (fixed epoch 32 used for all evaluations — zero held-out epoch selection).
  - Seeds `s0..s4` (`seed = 1000*(cfg['seed'] + fold['fold']) + s`) across all `13` folds (`3` V1 + `10` LONO):
    - `TCN_onset15`: reuse verified Approach 38 `s0, s1` (`26` fits, SHA-256 verified) + train `s2, s3, s4` (`39` new fits).
    - `TCN_onset5_15`: train `s0..s4` (`65` new fits).
    - Total new fits: **`104` TCN fits** (~52 min on M1 Pro MPS, strictly 2 CPU threads).
- **Strict leakage hygiene:**
  - V1 masks loss to the exact 60,000 uniformly sampled fit seconds per fold (`v1_fit_sample`).
  - No calibration or held-out labels enter feature construction, normalization, `pos_weight`, or training.
  - All thresholds are chosen strictly on unmasked calibration nights using the shared 201-quantile grid and `>=` decision rule (plus two preregistered diagnostic exact-PR variants).

## 4. Matched Controls & Preregistered Candidates (12 Variants)

### Frozen Controls (zero refitting)
1. `TCN_base_s04` — frozen 5-seed Candidate C TCN (`enriched_v1` 126 ch, seeds `s0..s4`, epoch 32, unmasked 201-quantile)
2. `C_pointwise` — frozen 5-seed Candidate C (`1/3 GRU + 1/3 TCN + 1/3 UNet`, expected `0.72776` V1 / `0.78703` LONO)
3. `C_infer_wake_mask` — frozen 5-seed Candidate C + zero-recalibration inference-only Wake mask (Approach 35 lead, expected `0.73348` V1 / `0.79443` LONO)
4. `TCN_onset15_s01` — frozen 2-seed Approach 38 `TCN_onset15` (`s0, s1`, expected `0.75308` V1 / `0.79414` LONO)

### New 5-Seed `TCN_onset15` (`cin=246`) Standalone & Candidate C Swap Variants
5. `TCN_onset15_s04` — standalone 5-seed `TCN_onset15` (1-to-1 matched against `TCN_base_s04`)
6. `C_replace_tcn_onset15_5seed_pointwise` — `1/3 * GRU_C_5seed + 1/3 * TCN_onset15_s04 + 1/3 * UNet_C_5seed` (unmasked 201-quantile)
7. **`C_replace_tcn_onset15_5seed_infer_wake` (PRESPECIFIED PRIMARY)** — `1/3 * GRU_C_5seed + 1/3 * TCN_onset15_s04 + 1/3 * UNet_C_5seed` with unmasked 201-quantile threshold + inference-only `(stage != Wake)` mask
8. `C_replace_tcn_onset15_5seed_exact_pr_infer_wake` (diagnostic) — same score + unmasked exact-PR threshold + inference-only Wake mask

### New 5-Seed Multi-Window `TCN_onset5_15` (`cin=366`) Variants
9. `TCN_onset5_15_s04` — standalone 5-seed `TCN_onset5_15` (1-to-1 matched against `TCN_onset15_s04` and `TCN_base_s04`)
10. `C_replace_tcn_onset5_15_5seed_infer_wake` — `1/3 * GRU_C_5seed + 1/3 * TCN_onset5_15_s04 + 1/3 * UNet_C_5seed` + inference-only Wake mask
11. `C_replace_tcn_both_onset_5seed_infer_wake` (diagnostic) — `1/3 * GRU_C_5seed + 1/6 * TCN_onset15_s04 + 1/6 * TCN_onset5_15_s04 + 1/3 * UNet_C_5seed` + inference-only Wake mask
12. `C_replace_tcn_onset5_15_5seed_exact_pr_infer_wake` (diagnostic) — `1/3 * GRU_C_5seed + 1/3 * TCN_onset5_15_s04 + 1/3 * UNet_C_5seed` + unmasked exact-PR threshold + inference-only Wake mask

## 5. Prespecified Primary Promotion Gate

`C_replace_tcn_onset15_5seed_infer_wake` passes the primary gate if and only if, compared against `C_infer_wake_mask` (`0.73348` V1 / `0.79443` LONO):
- LONO pooled F1 improves by **$\ge +0.005$** (i.e., $\ge 0.79943$),
- V1 pooled F1 improves by **$\ge +0.010$** (i.e., $\ge 0.74348$),
- At least **7/10** LONO nights improve, with no single LONO night regressing by more than `-0.015`.

## 6. Independent Verification Plan

An independent audit script (`experiments/tcn_onset_5seed_audit.py`) will verify:
1. Synthetic multi-window onset-contrast causality & exactness tests (`win=5` and `win=15`: naive loop vs vectorized `<1e-12`, future perturbation `0.0`, constant series `0.0`).
2. Synthetic masked `BCE(pos_weight=sqrt)` gradient zero-leakage test.
3. Exact reproduction (`0.00e+00` delta) of frozen controls `C_pointwise`, `C_infer_wake_mask`, and `TCN_onset15_s01`.
4. Independent recomputation of pooled, per-fold, and per-night F1/precision/recall/AP across all `281,520` seconds for all 12 variants under both V1 and LONO, plus exact `>=` binary decisions, calibration-only threshold replay, and zero Wake predictions on masked variants.
5. Protocol, source, and all 130 model artifact (`26` archived `s0, s1` + `104` newly trained) SHA-256 provenance.
