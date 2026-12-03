# Preregistered Experiment Plan: Fit-Night-Standardized Logit Blending with Moderate-Schedule Temporal Models

**Date:** 2026-12-03  
**Branch:** `experiment/2026-12-03-logit-blend`  
**Protocol:** Unchanged V1 (`configs/cv.json`, SHA-256 `9d5825f10315fc6dee6042eec354459c468b4706ac883f555a2a476ab05e0c15`)  
**Compute:** CPU only, strictly 2 CPU threads (`OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `VECLIB_MAXIMUM_THREADS=2`, `NUMEXPR_NUM_THREADS=2`, `torch.set_num_threads(2)`, `threadpool_limits(2)`).

## 1. Motivation and Primary Sources

Two prior runs under unchanged V1 established a clear mechanistic gap:
1. **2026-12-01 (`experiment/2026-12-01-temporal-multiscale`):** Non-causal sequence models (width-64 BiTCN and hidden-48 BiGRU, 25 epochs, `pos_weight=neg/pos`) on the 502 `multiscale_v1` features achieved genuine ranking complementarity with the V1 tree champion (`control_ensemble_hgb_catboost`, AP `0.846310` -> up to `0.851835` for BiGRU blend and `0.849603` for BiTCN blend). However, 25-epoch training under `pos_weight ≈ 35` saturated neural probabilities near 0/1, distorting raw probability averaging (`0.5 * p_champ + 0.5 * p_neural`) and causing 40–80x fold calibration threshold swings (`0.012` to `0.983`), dropping thresholded F1 to `0.735338`.
2. **2026-12-02 (`experiment/2026-12-02-regularized-temporal`):** Reducing BiTCN to width 32, dropout 0.35, 7 epochs, and **unweighted** BCE caused severe underfitting (standalone AP dropped from `0.794594` to `0.673425`; blend AP dropped to `0.830604`), and calibration-only temperature scaling could not recover ranking or F1 (`0.740371`).

This run tests the prespecified next hypothesis from `reports/FINDINGS.md`: **fit-night-standardized logit blending** with fixed equal component weight (0.5/0.5) and calibration-only threshold selection, paired with moderate-schedule class-weighted temporal models (12 epochs, dropout 0.25, `pos_weight=neg/pos`) that preserve minority-class ranking without 25-epoch saturation.

### Primary Sources (accessed 2026-12-03)
- **Jain, A. K., Nandakumar, K., & Ross, A. (2005).** *"Score normalization in multimodal biometric systems."* *Pattern Recognition*, 38(12), 2270–2285. https://doi.org/10.1016/j.patcog.2005.01.012 (Elsevier copyright; abstract/summary reviewed). *Hypothesis:* Z-score normalization fitted strictly on training data aligns heterogeneous score locations and scales across model families before fixed sum fusion.
- **Genest, C., & Zidek, J. V. (1986).** *"Combining Probability Distributions: A Critique and an Annotated Bibliography."* *Statistical Science*, 1(1), 114–135. https://doi.org/10.1214/ss/1177013825 (IMS open access) and **Satopää, V. A., Baron, J., Foster, D. P., Mellers, B. A., & Tetlock, P. E. (2014).** *"Combining Multiple Probability Predictions Using a Simple Logit Model."* *International Journal of Forecasting*, 30(2), 344–356. https://doi.org/10.1016/j.ijforecast.2013.09.009 (Elsevier copyright; abstract/summary reviewed). *Hypothesis:* Combining classifiers in log-odds (logit) space avoids probability compression and saturation distortion near 0 and 1 under strong class imbalance (~2.8% positives).
- **Kittler, J., Hatef, M., Duin, R. P. W., & Matas, J. (1998).** *"On Combining Classifiers."* *IEEE TPAMI*, 20(3), 226–239. https://doi.org/10.1109/34.667881 (IEEE copyright; summary reviewed). *Hypothesis:* Fixed equal-weight additive fusion is more resilient to estimation variance than learned combiners when few whole nights are available.
- **Bai, S., Kolter, J. Z., & Koltun, V. (2018).** *"An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling."* https://arxiv.org/abs/1803.01271 (arXiv non-exclusive license) and **Cho, K., et al. (2014).** *"Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation."* https://arxiv.org/abs/1406.1078 (arXiv non-exclusive license). *Hypothesis:* Dilated temporal convolutional (BiTCN) and bidirectional recurrent (BiGRU) encoders capture multi-second arousal morphology on top of per-second multiscale features.

## 2. Exact Method and Zero-Leakage Protocol

- **Splits and sampling:** Exact V1 `configs/cv.json` (3 folds by whole night; 60,000 uniformly sampled fit seconds per fold with seed `42 + fold`; full calibration night; full outer validation nights covering all 281,520 labeled seconds once).
- **Features:** Unchanged 502-feature `multiscale_v1` (`combined` variant). Retains the documented offline label-free whole-night median/IQR normalization and ±60 s past/future context confined to each recording (zero labels used in feature construction).
- **Neural preprocessing & training:**
  - `StandardScaler` fit strictly on the fold's 60,000 sampled fit seconds; inputs clipped to `[-8.0, 8.0]`.
  - Per-timestep `ChannelLayerNorm` (verified chunk-vs-full-sequence invariant).
  - Each fit night partitioned independently into 512 s core chunks with 64 s edge halos; masked `BCEWithLogitsLoss(pos_weight=neg/pos)` computed strictly on the 60,000 sampled fit seconds (unmasked labels contribute 0.0 to loss).
  - Optimizer: `AdamW(lr=1e-3, weight_decay=1e-2)`, cosine LR schedule, gradient clipping `max_norm=5.0`, batch size 16, **12 epochs**, dropout **0.25**.
  - Architectures:
    - `bitcn_w64_e12_pw`: width 64, 4 residual dilated blocks with kernel 5 and dilations `(1, 2, 4, 8)` (receptive field 121 s <= `2 * HALO + 1 = 129 s`).
    - `bigru_h48_e12_pw`: linear projection to 64 + LayerNorm + GELU + dropout 0.25 + 2-layer BiGRU (hidden 48 per direction) + linear head.
  - Inference outputs exact pre-sigmoid logits `z` on full fit, calibration, and validation nights (with 64 s edge-padded halo).
- **Fit-night-standardized logit blending:**
  - For probability-output models (HGB, CatBoost, local champion ensemble), convert probabilities to logits via `z = log(p / (1 - p))` after clipping `p` to `[1e-6, 1 - 1e-6]`.
  - For neural models, use exact pre-sigmoid logits `z` directly.
  - For each fold `k` and component model `m`, compute `mu_{m,k} = mean(z_{m,k}[fit_nights])` and `sigma_{m,k} = max(std(z_{m,k}[fit_nights]), 1e-6)` using **only the fold's fit nights** (zero calibration or validation data used).
  - Standardized score: `z_tilde_{m,k}(t) = (z_{m,k}(t) - mu_{m,k}) / sigma_{m,k}`.
  - Fixed equal-weight blend: `s_blend(t) = 0.5 * z_tilde_A(t) + 0.5 * z_tilde_B(t)`.
- **Cutoff selection:** Strictly on each fold's calibration night using the shared 201-quantile grid and `>=` decision convention. No parameters, weights, or thresholds are adjusted after viewing outer validation nights.

## 3. Prespecified Candidates and Controls

### Matched V1 Controls (must reproduce historical pooled F1 with `0.0` float delta)
1. `control_hgb_multiscale_smooth5` (expected `0.743295`)
2. `control_catboost_depth6` (expected `0.741658`)
3. `control_ensemble_hgb_catboost` (expected `0.747288`)

### Standalone Neural Candidates
4. `bitcn_w64_e12_pw`
5. `bigru_h48_e12_pw`

### Fusion Candidates (all fixed 0.5/0.5 weights, calibration-only cutoff)
6. `zlogit_hgb_catboost` — fit-night-standardized logit blend of HGB + CatBoost (pure tree-family logit-fusion control)
7. `prob_blend_champ_bitcn` — raw-probability 0.5/0.5 blend of local champion + BiTCN (matched probability-space control)
8. `zlogit_blend_champ_bitcn` — **(PRESPECIFIED PRIMARY)** fit-night-standardized logit 0.5/0.5 blend of local champion + BiTCN
9. `prob_blend_champ_bigru` — raw-probability 0.5/0.5 blend of local champion + BiGRU (matched probability-space control)
10. `zlogit_blend_champ_bigru` — fit-night-standardized logit 0.5/0.5 blend of local champion + BiGRU

## 4. Promotion, Audit, and Submission Gates

- **Audit:** Independent audit script verifies all 281,520 seconds, labels, fold assignments, calibration-only 201-quantile thresholds, `>=` binary decisions, pooled/fold/per-night F1/precision/recall/AP, fit-night standardization statistics (`mu`, `sigma`), exact blend reconstruction (`max_abs_diff <= 1e-12`), fit-sample index hashes, and synthetic invariance checks (unmasked-label zero-gradient check, chunk-vs-full-night halo equivalence for BiTCN, and exact logit standardization formula check).
- **Promotion gate:** Promote only if the prespecified primary candidate (`zlogit_blend_champ_bitcn`) shows a clear, consistent pooled F1 improvement over the matched local champion (`0.747288`) across folds and nights without severe single-night regressions.
- **Submission gate:** ZERO Kaggle submissions this run regardless of local result because live Kaggle history, quota, and reset verification is blocked behind the locked macOS session (`CGSSessionScreenIsLocked=true`, no Kaggle CLI, HTTP 404/401 on unauthenticated endpoints).
