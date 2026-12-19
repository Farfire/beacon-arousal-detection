# Approach 37 Preregistration — Masked BCE + Soft-Dice Loss for Full-Night Neural Arousal Segmentation

**Date:** 2026-12-19
**Branch:** `experiment/2026-12-19-bce-dice-neural`
**Protocols:** Unchanged V1 (`configs/cv.json`, SHA-256 `9d5825f10315fc6dee6042eec354459c468b4706ac883f555a2a476ab05e0c15`, 60,000 sampled fit seconds per fold) and unchanged LONO (`configs/lono_v1.json`, SHA-256 `163cff86b5f7c4dfaf22414a2e90223746d10cb71a43ff3364efd157ec74198d`, all fit seconds per fold).
**Compute environment:** Local MacBook M1 Pro (PyTorch MPS backend, CPU threads strictly capped at 2 via `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `torch.set_num_threads(2)`). HubIA DGX SSH returned `Permission denied (publickey,password)` during preflight; live Kaggle access/CLI remains unavailable, so **zero** Kaggle submissions will be made in this run.

## 1. Primary Sources & Motivation

1. **Milletari, F., Navab, N., & Ahmadi, S.-A. (2016).** *V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation.* arXiv:1606.04797 (`https://arxiv.org/abs/1606.04797`, accessed 2026-12-19, arXiv non-exclusive license).
   - *Motivated idea:* Optimizing a differentiable Soft-Dice overlap objective directly addresses severe foreground–background class imbalance (~2.8% arousal seconds in Beacon) and aligns training with the competition's pooled F1 metric.
2. **Taghanaki, S. A., Zheng, Y., Zhou, S. K., Georgescu, B., Sharma, P., Xu, D., Comaniciu, D., & Hamarneh, G. (2019).** *Combo Loss: Handling Input and Output Imbalance in Multi-Organ Segmentation.* *Computerized Medical Imaging and Graphics* / arXiv:1805.02798 (`https://arxiv.org/abs/1805.02798`, accessed 2026-12-19, arXiv non-exclusive license).
   - *Motivated idea:* Combining unweighted Binary Cross-Entropy (smooth per-second probability gradients) with batch-level Soft-Dice (global overlap / F1 objective) balances false positives and false negatives without requiring aggressive `pos_weight` upweighting.
3. **Ma, J., Chen, J., Ng, M., Huang, R., Li, Y., Li, C., Yang, X., & Martel, A. L. (2021).** *Loss Odyssey in Medical Image Segmentation* (preprint *Segmentation Loss Odyssey*, arXiv:2005.13449, `https://arxiv.org/abs/2005.13449`, accessed 2026-12-19, published in *Medical Image Analysis*).
   - *Motivated idea:* Compound CE + Dice losses are empirically the most robust family for imbalanced boundary segmentation and avoid the early-training gradient instability of pure Dice loss.

## 2. Scientific Hypothesis

Approaches 33–36 established that frozen Candidate C neural probabilities (`BiGRU`, `TCN`, `1D U-Net` trained with `BCEWithLogitsLoss(pos_weight=sqrt(neg/pos))`) suffer from three structural limitations that score-space postprocessing alone cannot resolve:
1. **Short-event misses:** `85/190` arousals of duration $\le 5\text{ s}$ are missed completely under LONO.
2. **Boundary over-prediction:** `679` false-positive seconds inside predicted runs that overlap a real arousal (even after `C_infer_wake_mask`).
3. **Architecture-dependent miscalibration:** Approach 36 showed `TCN` is systematically overconfident ($T \approx 1.62$) and `1D U-Net` is underconfident ($T \approx 0.83$) under `pos_weight=sqrt(neg/pos)`.

**Hypothesis:** Replacing `BCE(pos_weight=sqrt)` with an equal-weight compound loss of unweighted BCE and batch-level masked Soft-Dice:

$$\mathcal{L}_{\text{Combo}}(z, y, m) = 0.5\,\mathcal{L}_{\text{BCE}(w_+=1)}(z, y, m) + 0.5\,\left(1 - \frac{2\sum_{b,t} m_{b,t}\sigma(z_{b,t})y_{b,t} + \epsilon}{\sum_{b,t} m_{b,t}\sigma(z_{b,t}) + \sum_{b,t} m_{b,t}y_{b,t} + \epsilon}\right), \quad \epsilon = 1.0$$

will (a) sharpen arousal onset/offset boundaries (reducing overlap FP seconds), (b) improve calibration polarity (pulling per-architecture NLL temperatures closer to `1.0`), and (c) provide complementary probability estimates that lift pooled F1 when blended with Candidate C and paired with zero-recalibration inference-only Wake masking (`C_infer_wake_mask`).

## 3. Experimental Design & Strict Matching

- **Inputs & normalization:** Exact `enriched_v1` 126-column features (`120` channel amplitude/bandpower measurements + `6` expert sleep-stage one-hots) with label-free per-night `rankgauss` normalization (explicit offline full-night normalization exception retained identically to Approach 31 / Candidate C).
- **Architectures trained (MPS-fast Candidate C architectures):**
  - `TCN` (`tcn_rankgauss_L256_bcedice_d0.1`, receptive field $\pm 254\text{ s}$, `L=256`, `w=64`, `dropout=0.1`, `weight_decay=1e-2`, `182,913` params)
  - `1D U-Net` (`unet_rankgauss_L2048_bcedice_d0.1`, 4 downsamplings, `L=2048`, `ch=(32,64,128,256)`, `dropout=0.1`, `weight_decay=1e-2`, `2,636,193` params)
  - *(Note: `BiGRU` is omitted from local training because PyTorch MPS GRU falls back to slow CPU execution at ~109 s/fit.)*
- **Schedule & seeds:** Exact Candidate C schedule (`AdamW`, `max_lr=1e-3`, `OneCycleLR(pct_start=0.1)`, grad-clip `1.0`, `TOKENS_PER_BATCH=16384`, `32` epochs with checkpoints at `4, 8, 16, 32`; **fixed epoch 32** used for all evaluations — no held-out epoch selection). Two matched seeds `s0, s1` (`seed = 1000*(cfg['seed'] + fold['fold']) + s`) across all **13 folds** (`3` V1 + `10` LONO) = **52 fits total** (`26` TCN + `26` U-Net).
- **Strict leakage hygiene:**
  - On V1, `mb` masks **both** the BCE term and the Soft-Dice numerator/denominator to the exact 60,000 sampled fit seconds per fold.
  - No calibration or held-out labels enter training or checkpoint selection.
  - All thresholds are chosen strictly on unmasked calibration nights using the shared 201-quantile grid and `>=` decision rule (plus one diagnostic exact-PR variant).

## 4. Matched Controls & Preregistered Candidates

### Controls (reused frozen from Approach 31 / Candidate C — zero refitting)
1. `TCN_bce_pwsqrt_s01` — frozen Candidate C TCN seeds `s0, s1` (unmasked 201-quantile)
2. `UNet_bce_pwsqrt_s01` — frozen Candidate C U-Net seeds `s0, s1` (unmasked 201-quantile)
3. `TCN_UNet_bce_pwsqrt_s01` — equal 50/50 average of frozen TCN + U-Net seeds `s0, s1`
4. `C_pointwise` — frozen 5-seed Candidate C (`GRU+TCN+UNet`, expected `0.72776` V1 / `0.78703` LONO)
5. `C_infer_wake_mask` — frozen 5-seed Candidate C + zero-recalibration inference-only Wake mask (Approach 35 lead, expected `0.73348` V1 / `0.79443` LONO)

### New BCE + Soft-Dice Standalone & Ensemble Variants
6. `TCN_bce_dice_s01` — new BCE+Soft-Dice TCN seeds `s0, s1` (matched 1-to-1 against `TCN_bce_pwsqrt_s01`)
7. `UNet_bce_dice_s01` — new BCE+Soft-Dice U-Net seeds `s0, s1` (matched 1-to-1 against `UNet_bce_pwsqrt_s01`)
8. `TCN_UNet_bce_dice_s01` — equal 50/50 average of new BCE+Soft-Dice TCN + U-Net seeds `s0, s1`
9. `C_plus_dice_50_50_pointwise` — `0.5 * C_5seed + 0.5 * TCN_UNet_bce_dice_s01` (unmasked 201-quantile)
10. **`C_plus_dice_50_50_infer_wake` (PRESPECIFIED PRIMARY)** — `0.5 * C_5seed + 0.5 * TCN_UNet_bce_dice_s01` with unmasked 201-quantile threshold + inference-only `(stage != Wake)` mask
11. `C_replace_tcn_unet_dice_infer_wake` (diagnostic) — `1/3 * GRU_C_5seed + 1/3 * TCN_bce_dice_s01 + 1/3 * UNet_bce_dice_s01` + inference-only Wake mask
12. `C_plus_dice_50_50_exact_pr_infer_wake` (diagnostic) — `0.5 * C_5seed + 0.5 * TCN_UNet_bce_dice_s01` with unmasked exact-PR threshold + inference-only Wake mask

## 5. Prespecified Primary Promotion Gate

`C_plus_dice_50_50_infer_wake` passes the primary gate if and only if, compared against `C_infer_wake_mask` (`0.73348` V1 / `0.79443` LONO):
- LONO pooled F1 improves by **$\ge +0.003$** (i.e., $\ge 0.79743$),
- V1 pooled F1 is **non-negative** ($\ge 0.73348$),
- At least **7/10** LONO nights improve, with no single LONO night regressing by more than `-0.015`.

Secondary diagnostics (reported for all variants, not used for post-hoc selection): pooled/fold/per-night F1, precision, recall, threshold-free AP, $\le 5\text{ s}$ short-event misses, unmatched false-alarm runs, overlap boundary over-prediction seconds, and calibration-only NLL temperature $T$.

## 6. Independent Verification Plan

An independent audit script (`experiments/bce_dice_neural_audit.py`) will verify:
1. Synthetic masked BCE + Soft-Dice gradient zero-leakage test (perturbing unmasked targets produces `0.0` change in loss and gradients) and analytical Dice identity test.
2. Exact reproduction (`0.00e+00` delta) of frozen controls `C_pointwise` and `C_infer_wake_mask`.
3. Re-computation of pooled, per-fold, and per-night F1/precision/recall/AP across all `281,520` seconds for all 12 variants under both V1 and LONO, plus exact `>=` binary decision and calibration-only threshold verification.
4. Protocol, source, and artifact SHA-256 provenance.
