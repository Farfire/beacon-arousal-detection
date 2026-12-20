# Approach 38 Preregistration — Explicit Short-Window Onset Contrast Inputs (`enriched_v1 + past-15s delta`) for Full-Night Neural Arousal Detection

**Date:** 2026-12-20
**Branch:** `experiment/2026-12-20-onset-contrast-neural`
**Protocols:** Unchanged V1 (`configs/cv.json`, SHA-256 `9d5825f10315fc6dee6042eec354459c468b4706ac883f555a2a476ab05e0c15`, 60,000 sampled fit seconds per fold) and unchanged LONO (`configs/lono_v1.json`, SHA-256 `163cff86b5f7c4dfaf22414a2e90223746d10cb71a43ff3364efd157ec74198d`, all fit seconds per fold).
**Compute environment:** Local MacBook M1 Pro (PyTorch 2.14.1 MPS backend, CPU threads strictly capped at 2 via `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `torch.set_num_threads(2)`). Live Kaggle CLI/credentials/browser remain unavailable (`kaggle` absent, `~/.kaggle/` absent, leaderboard HTTP 404, submissions API HTTP 401), so **zero** Kaggle submissions will be made in this run.

## 1. Primary Sources & Motivation

1. **Berry, R. B., Budhiraja, R., Gottlieb, D. J., Gozal, D., Iber, C., Kapur, V. K., Marcus, C. L., Mehra, R., Parthasarathy, S., Quan, S. F., Redline, S., Strohl, K. P., Davidson Ward, S. L., & Tangredi, M. M. (2012).** *Rules for Scoring Respiratory Events in Sleep: Update of the 2007 AASM Manual for the Scoring of Sleep and Associated Events.* *Journal of Clinical Sleep Medicine*, 8(5), 597–619 (`https://pmc.ncbi.nlm.nih.gov/articles/PMC3459210/`, accessed 2026-12-20, publisher copyright / PMC open access).
   - *Motivated idea:* AASM v2.0 defines an EEG arousal as an abrupt shift of EEG frequency (alpha, theta, and/or frequencies >16 Hz, excluding spindles) lasting $\ge 3\text{ s}$ with **at least 10 seconds of stable sleep preceding the change**, plus a concurrent chin EMG increase ($\ge 1\text{ s}$) during REM sleep. Arousal onset is therefore fundamentally a **local contrast** against the immediately preceding 10–15 s sleep baseline rather than an absolute signal level.
2. **Plešinger, F., Nejedlý, P., Viscor, I., Halámek, J., & Jurák, P. (2018).** *Automated Sleep Arousal Detection Based on EEG Envelograms.* *Computing in Cardiology (CinC) 2018*, Vol. 45 (`https://www.cinc.org/archives/2018/pdf/CinC2018-043.pdf`, accessed 2026-12-20, CC BY 4.0 via PhysioNet/CinC).
   - *Motivated idea:* Contrasting brief high-frequency EEG/EMG envelopes against a preceding floating background window directly isolates transient micro-arousals from slow stage-dependent drift across the night.
3. **Brink-Kjær, A., Olesen, A. N., Peppard, P. E., Stone, K. L., Jennum, P., Mignot, E., & Sorensen, H. B. D. (2020).** *Automatic detection of cortical arousals in sleep and their contribution to daytime sleepiness.* *Clinical Neurophysiology*, 131(6), 1187–1203; preprint arXiv:1906.01700 (`https://arxiv.org/abs/1906.01700`, accessed 2026-12-20, arXiv non-exclusive license; DOI `10.1016/j.clinph.2020.02.027`).
   - *Motivated idea:* End-to-end 1-second neural arousal detectors trained on full-night PSG benefit from combining local spectral/amplitude shifts with multi-scale temporal context across EEG, EOG, and chin EMG.

## 2. Scientific Hypothesis

Approaches 33–37 established that:
1. Frozen Candidate C (`BiGRU + TCN + 1D U-Net` on 126-channel `rankgauss`-normalized `enriched_v1` with `BCE(pos_weight=sqrt(neg/pos))`) paired with zero-recalibration inference-only Wake masking (`C_infer_wake_mask`) reaches `0.73348` V1 / `0.79443` LONO with `0/10` regressed nights, but still misses `85/190` short ($\le 5\text{ s}$) arousals under LONO.
2. Score-space postprocessing on frozen Candidate C (Approaches 33–36) and Soft-Dice loss reweighting (Approach 37) did not beat `C_infer_wake_mask` on LONO; Soft-Dice increased overconfidence on both architectures and degraded `1D U-Net` (`-0.021` LONO F1, `-0.032` AP).

**Root-cause mechanism hypothesized:** Candidate C applies a **nonlinear monotonic warp** (`rankgauss`) across each entire night to raw 1-second channel measurements $M_t \in \mathbb{R}^{120}$ *before* the neural network sees the sequence. That nonlinear warp distorts the additive log-power / log-amplitude jump $M_t - \bar{M}^{\text{past15}}_t$ that defines an AASM arousal onset relative to the preceding 10–15 s of stable sleep, especially for brief ($\le 5\text{ s}$) arousals arising from quiet N2/N3 sleep.

**Hypothesis:** Computing explicit **pre-rankgauss causal 15-second onset contrasts** per night (strictly label-free):

$$\bar{M}^{\text{past15}}_t = \frac{1}{15}\sum_{k=1}^{15} M_{\max(0,\, t-k)}, \qquad \Delta^{\text{onset15}}_t = M_t - \bar{M}^{\text{past15}}_t \in \mathbb{R}^{120}$$

concatenating $[M_t, \Delta^{\text{onset15}}_t] \in \mathbb{R}^{240}$, applying the exact same label-free per-night `rankgauss` normalization to all 240 continuous channels, and appending the 6 sleep-stage one-hots (`cin = 246`), while keeping the **exact Candidate C loss** (`BCEWithLogitsLoss(pos_weight=sqrt(neg/pos))`), architectures, schedule, and seeds unchanged, will:
1. Improve standalone `TCN` and `1D U-Net` discrimination (pooled F1 and threshold-free AP) and reduce $\le 5\text{ s}$ short-event misses relative to their 1-to-1 matched 126-channel controls (`TCN_base_s01`, `UNet_base_s01`).
2. Lift pooled F1 when blended 50/50 with frozen 5-seed Candidate C and paired with zero-recalibration inference-only Wake masking (`C_plus_onset15_50_50_infer_wake`).

## 3. Experimental Design & Strict Single-Variable Control

- **Inputs & normalization:**
  - Base `enriched_v1`: 120 raw 1-second measurements (12 channels $\times$ 10 features: 4 `log1p` amplitude stats + 6 `log10` relative bandpowers) + 6 expert sleep-stage one-hots.
  - New `enriched_onset15` (246 channels): `[rankgauss(M_t), rankgauss(M_t - past15_mean(M_t)), stage_onehot]`, where `past15_mean` uses exclusive past seconds `t-15..t-1` with first-second edge padding before `t=0`.
  - **Offline disclosure:** The onset contrast itself is strictly causal (past 15 s only) and label-free, while per-night `rankgauss` normalization and the non-causal `TCN` / `1D U-Net` receptive fields remain offline full-night operations (explicitly retained identically to Approach 31 / Candidate C).
- **Architectures trained (MPS-fast Candidate C architectures):**
  - `TCN` (`tcn_onset15_rankgauss_L256_bcepwsqrt_d0.1`, `cin=246`, `L=256`, `w=64`, `dropout=0.1`, `weight_decay=1e-2`, `190,593` params vs `182,913` baseline).
  - `1D U-Net` (`unet_onset15_rankgauss_L2048_bcepwsqrt_d0.1`, `cin=246`, `L=2048`, `ch=(32,64,128,256)`, `dropout=0.1`, `weight_decay=1e-2`, `2,663,073` params vs `2,636,193` baseline).
  - *(Note: `BiGRU` is omitted from local MPS training because PyTorch MPS GRU falls back to slow CPU execution.)*
- **Loss, schedule & seeds (exact Candidate C match):**
  - Masked `BCEWithLogitsLoss(pos_weight=sqrt(neg/pos))` where `neg` and `pos` are computed strictly on each fold's masked fit-night labels.
  - `AdamW(lr=1e-3, weight_decay=1e-2)`, `OneCycleLR(max_lr=1e-3, pct_start=0.1)`, grad-clip `1.0`, `TOKENS_PER_BATCH=16384`, `32` epochs (checkpoints at `4, 8, 16, 32`; **fixed epoch 32** used for all evaluations — no held-out epoch selection).
  - Two matched seeds `s0, s1` (`seed = 1000*(cfg['seed'] + fold['fold']) + s`) across all **13 folds** (`3` V1 + `10` LONO) = **52 fits total** (`26` TCN + `26` U-Net).
- **Strict leakage hygiene:**
  - On V1, `mb` masks loss to the exact 60,000 uniformly sampled fit seconds per fold (`v1_fit_sample`).
  - No calibration or held-out labels enter feature construction, normalization, `pos_weight`, or training.
  - All thresholds are chosen strictly on unmasked calibration nights using the shared 201-quantile grid and `>=` decision rule (plus one diagnostic exact-PR variant).

## 4. Matched Controls & Preregistered Candidates

### Frozen Controls (reused from archived Approach 31 / Candidate C — zero refitting)
1. `TCN_base_s01` — frozen Candidate C TCN (`enriched_v1` 126 ch, seeds `s0, s1`, epoch 32, unmasked 201-quantile)
2. `UNet_base_s01` — frozen Candidate C 1D U-Net (`enriched_v1` 126 ch, seeds `s0, s1`, epoch 32, unmasked 201-quantile)
3. `TCN_UNet_base_s01` — equal 50/50 average of frozen `TCN_base_s01 + UNet_base_s01`
4. `C_pointwise` — frozen 5-seed Candidate C (`GRU+TCN+UNet`, expected `0.72776` V1 / `0.78703` LONO)
5. `C_infer_wake_mask` — frozen 5-seed Candidate C + zero-recalibration inference-only Wake mask (Approach 35 lead, expected `0.73348` V1 / `0.79443` LONO)

### New Onset-Contrast (`enriched_onset15`, 246-ch) Standalone & Ensemble Variants
6. `TCN_onset15_s01` — new onset-contrast TCN seeds `s0, s1` (1-to-1 matched against `TCN_base_s01`)
7. `UNet_onset15_s01` — new onset-contrast 1D U-Net seeds `s0, s1` (1-to-1 matched against `UNet_base_s01`)
8. `TCN_UNet_onset15_s01` — equal 50/50 average of `TCN_onset15_s01 + UNet_onset15_s01` (matched against `TCN_UNet_base_s01`)
9. `C_plus_onset15_50_50_pointwise` — `0.5 * C_5seed + 0.5 * TCN_UNet_onset15_s01` (unmasked 201-quantile)
10. **`C_plus_onset15_50_50_infer_wake` (PRESPECIFIED PRIMARY)** — `0.5 * C_5seed + 0.5 * TCN_UNet_onset15_s01` with unmasked 201-quantile threshold + inference-only `(stage != Wake)` mask
11. `C_replace_tcn_unet_onset15_infer_wake` (diagnostic) — `1/3 * GRU_C_5seed + 1/3 * TCN_onset15_s01 + 1/3 * UNet_onset15_s01` + inference-only Wake mask
12. `C_plus_onset15_50_50_exact_pr_infer_wake` (diagnostic) — `0.5 * C_5seed + 0.5 * TCN_UNet_onset15_s01` with unmasked exact-PR threshold + inference-only Wake mask

## 5. Prespecified Primary Promotion Gate

`C_plus_onset15_50_50_infer_wake` passes the primary gate if and only if, compared against `C_infer_wake_mask` (`0.73348` V1 / `0.79443` LONO):
- LONO pooled F1 improves by **$\ge +0.003$** (i.e., $\ge 0.79743$),
- V1 pooled F1 is **non-negative** ($\ge 0.73348$),
- At least **7/10** LONO nights improve, with no single LONO night regressing by more than `-0.015`.

Secondary diagnostics (reported for all variants, not used for post-hoc selection): pooled/fold/per-night F1, precision, recall, threshold-free AP, $\le 5\text{ s}$ short-event misses, unmatched false-alarm runs, overlap boundary over-prediction seconds, and calibration-only NLL temperature $T$.

## 6. Independent Verification Plan

An independent audit script (`experiments/onset_contrast_audit.py`) will verify:
1. Synthetic onset-contrast causality and exactness test (independent naive loop matches vectorized cumsum to `<1e-6`, future perturbation at `t+1..T-1` produces `0.0` change in `Delta_t`, constant series yields `0.0` contrast).
2. Synthetic masked `BCE(pos_weight=sqrt)` gradient zero-leakage test (perturbing unmasked targets produces `0.0` change in loss and gradients).
3. Exact reproduction (`0.00e+00` delta) of frozen controls `C_pointwise` and `C_infer_wake_mask`.
4. Independent recomputation of pooled, per-fold, and per-night F1/precision/recall/AP across all `281,520` seconds for all 12 variants under both V1 and LONO, plus exact `>=` binary decision, calibration-only threshold replay, and zero Wake predictions on masked variants.
5. Protocol, source, and artifact SHA-256 provenance.
