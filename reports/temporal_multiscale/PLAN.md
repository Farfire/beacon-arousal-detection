# Preregistration: Bounded Temporal Neural Models on Multiscale V1 Features

**Date:** 2026-12-01  
**Branch:** `experiment/2026-12-01-temporal-multiscale`  
**Protocol:** Unchanged V1 (`configs/cv.json`, SHA-256 `9d5825f10315fc6dee6042eec354459c468b4706ac883f555a2a476ab05e0c15`)  
**Resource constraint:** Strictly 2 CPU threads per run (`OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `VECLIB_MAXIMUM_THREADS=2`, `NUMEXPR_NUM_THREADS=2`, `torch.set_num_threads(2)`, `threadpoolctl.threadpool_limits(limits=2)`). CPU execution only for deterministic reproducibility.

## 1. Motivation and Prior Failure Analysis

The earlier temporal neural experiment (`experiment/2026-11-14-temporal`, `conv46_causal31_e12` pooled F1 `0.522796`, `conv46_causal31_e40` pooled F1 `0.468083`) trailed the multiscale gradient-boosted tree public champion (`hgb_multiscale_combined_smooth5`, pooled F1 `0.743295`, verified Kaggle public F1 `0.74500`) and local champion (`normalized_catboost_hgb_equalweight`, pooled F1 `0.747288`, Kaggle public F1 `0.65459`). Four concrete limitations explain that gap:

1. **Input representation:** `conv46_causal31` used only 46 grouped features without per-night median/IQR normalization, whereas per-night robust normalization alone raised tree F1 from `0.5801` to `0.7037`.
2. **Strict causality:** `conv46_causal31` used a 31-second past-only causal window, excluding post-onset signal context, whereas offline multiscale models use ±60 s past and future context to resolve arousal offset and brief shifts.
3. **Capacity:** `conv46_causal31` had only 3,905 parameters.
4. **Device/epoch confound:** The 40-epoch run switched to MPS while the 12-epoch run ran on CPU.

This experiment addresses backlog item `TODO.md` ("Review bounded temporal modeling on existing 502 normalized multiscale features, after inspecting prior conv46 failures; preserve V1 sampled center targets") under the exact unchanged V1 protocol.

## 2. Primary Sources and Licenses

All sources were accessed on **2026-12-01**. No external datasets or pretrained weights are downloaded.

| Source | URL | License / Type | Hypothesis Motivated |
|---|---|---|---|
| Bai, Kolter, & Koltun (2018), *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling* | https://arxiv.org/abs/1803.01271 (reference code: https://github.com/locuslab/TCN) | arXiv preprint; reference code MIT License | Residual dilated 1D convolutions expand the temporal receptive field exponentially without recurrent bottlenecks and serve as a strong sequence baseline over per-second features. |
| Howe-Patterson, Pourbabaee, & Benard (2019), *SleepNet: Automated Sleep Analysis via Dense Convolutional Neural Network Using Physiological Time Series* | https://arxiv.org/abs/1903.04377 | arXiv preprint (PhysioNet/CinC 2018) | Combining local multi-scale physiological features with bidirectional recurrent sequence modeling captures arousal onset, duration (typically 3–23 s), and offset across full-night recordings. |
| Warrick & Homsi (2018), *Sleep Arousal Detection from Polysomnography using the Scattering Transform and Recurrent Neural Networks* | https://arxiv.org/abs/1810.08875 | arXiv preprint (PhysioNet/CinC 2018) | Recurrent layers trained over time-frequency/spectral features capture temporal arousal dynamics beyond independent frame classifiers. |
| PyTorch Official Documentation (`torch.nn.Conv1d`, `torch.nn.GRU`, `torch.nn.GroupNorm`, `torch.nn.BCEWithLogitsLoss`, `torch.optim.AdamW`, `torch.optim.lr_scheduler.CosineAnnealingLR`) | https://pytorch.org/docs/stable/nn.html | BSD-3-Clause License | Exact numerical APIs for dilated 1D convolutions, bidirectional GRU, group normalization (batch-size invariant between chunked training and full-night inference), and class-weighted binary cross-entropy. |

## 3. Hypotheses

1. **H1 (Standalone neural recovery):** Non-causal sequence models (**BiTCN** and **BiGRU**) operating on per-night normalized `multiscale_v1` features and trained strictly on the exact V1 60,000 sampled center targets per fold will substantially exceed the historical causal neural baseline (`0.522796`).
2. **H2 (Raw vs normalized-only neural input):** Removing the 120 raw unnormalized columns (`bitcn_multiscale_382_norm` vs `bitcn_multiscale_502`) will be tested as a clean ablation to check whether raw cross-night amplitude offsets hurt neural generalization even after fold-fit standardization.
3. **H3 (Tree + Temporal complementarity, Primary):** Blending a non-causal temporal neural network with the V1 tree champions in a fixed equal-weight (`0.5 / 0.5`) probability average will reduce errors relative to both V1 champions because dilated convolutions / recurrent states model sharp multi-second transitions directly across time rather than only fixed rolling means.

## 4. Exact Frozen Evaluation Protocol (Unchanged V1)

- **Splits:** `configs/cv.json` (3 folds, whole-night separation; fold 0 fit `[1,2,4,5,7]` cal `[8]` val `[0,3,6,9]`; fold 1 fit `[0,2,3,5,6,8]` cal `[9]` val `[1,4,7]`; fold 2 fit `[0,1,3,4,6,7]` cal `[9]` val `[2,5,8]`). All 10 labeled nights (281,520 seconds) are validated exactly once.
- **Fit sample:** Exactly `min(len(Y), 60000)` uniformly sampled seconds per fold via `np.random.default_rng(42 + fold).choice(len(Y), size=60000, replace=False)`, identical to `src/beacon/evaluation.py`.
- **Offline exception (explicit):** Identical to `multiscale_v1`: label-free per-night median/IQR normalization (`max(IQR, 0.05)`, clipped to `[-12, 12]`) and ±60 s exclusive past/future grouped context, plus non-causal sequence receptive field within each individual recording (never across nights). No labels from calibration or validation nights ever enter feature scaling, normalization, training, or model selection.
- **Standardization for neural models:** `StandardScaler` fit strictly on each fold's 60,000 sampled fit rows, applied to full nights and clipped to `[-8, 8]`.
- **Chunked masked sequence training (zero extra labels):** Each fit night is partitioned into non-overlapping 512-second core chunks with 64-second edge-replicated halo padding on each side (total chunk length 640 s). `BCEWithLogitsLoss(pos_weight=neg_fit/pos_fit)` is computed **strictly** on the exact V1 sampled `idx` indices inside each chunk's core 512 s region; non-sampled seconds contribute zero loss and zero label supervision. Every sampled index in `idx` appears in exactly one chunk mask per epoch.
- **Full-night inference:** At calibration and validation time, each night is scored independently as a full sequence with 64-second edge-replicated padding (cropped back to exact night length `T`), avoiding chunk-boundary artifacts.
- **Cutoff selection:** Strictly on each fold's calibration night using the shared 201-quantile grid and `>=` decision convention (`beacon.evaluation.calibrate`). No early stopping on calibration or validation nights; no refitting after calibration.
- **Reused-night caveat:** All 10 labeled nights have been reused across prior model selection; all V1 scores are exploratory development scores, not untouched test estimates.

## 5. Preregistered Candidates (Fixed Before Training)

### Matched V1 Controls (rerun & verified exact)
1. `control_hgb_multiscale_smooth5`: Public champion (`HistGradientBoostingClassifier`, 200 iter, 5 s uniform smoothing; expected pooled F1 `0.743295019`).
2. `control_catboost_depth6`: Normalized CatBoost (`CatBoostClassifier`, 600 iter, depth 6, 5 s uniform smoothing; expected pooled F1 `0.741658025`).
3. `control_ensemble_hgb_catboost`: Local champion (`0.5 * HGB + 0.5 * CatBoost`, calibration-only cutoff; expected pooled F1 `0.747287679`).

### Neural Sequence Models (3 architectures × 3 folds = 9 fits)
4. `bitcn_multiscale_502`: 502 combined features → `Conv1d(502, 64, k=1)` + per-timestep `LayerNorm(64)` + `GELU` → 4 residual dilated blocks (`d=1, 2, 4, 8`, `k=5`, `padding='same'`, two convs per block with per-timestep `LayerNorm(64)`, `GELU`, `Dropout(0.2)`, residual skip; receptive field = 121 s = ±60 s) → `Conv1d(64, 1, k=1)`. (Note: switched from `GroupNorm` to per-timestep `LayerNorm` before any training after pre-training synthetic unit test verified `GroupNorm` averages across sequence length `T`, breaking exact equivalence between 640 s training chunks and full-night inference.) Trained for fixed 25 epochs, AdamW (`lr=1e-3`, `weight_decay=1e-2`), `CosineAnnealingLR(T_max=25, eta_min=1e-5)`, batch size 16 chunks, gradient clip norm 5.0, seed `42 + fold`.
5. `bitcn_multiscale_382_norm`: Exact same BiTCN architecture and training recipe on the 382 normalized-only multiscale features (`variant='normalized'`, excluding the 120 raw columns).
6. `bigru_multiscale_502`: 502 combined features → `Linear(502, 64)` + `LayerNorm(64)` + `GELU` + `Dropout(0.2)` → 2-layer Bidirectional GRU (`hidden_size=48` per direction = 96, `dropout=0.2`) → `Linear(96, 1)`. Same 25-epoch AdamW/Cosine masked V1 training recipe, seed `42 + fold`.

### Fixed Equal-Weight Blends (Zero Tuned Weights)
7. `blend_hgb_bitcn502`: `0.5 * control_hgb_multiscale_smooth5 + 0.5 * bitcn_multiscale_502`
8. `blend_hgb_bitcn382`: `0.5 * control_hgb_multiscale_smooth5 + 0.5 * bitcn_multiscale_382_norm`
9. `blend_hgb_bigru502`: `0.5 * control_hgb_multiscale_smooth5 + 0.5 * bigru_multiscale_502`
10. `blend_champ_bitcn502` (**Prespecified Primary Candidate**): `0.5 * control_ensemble_hgb_catboost + 0.5 * bitcn_multiscale_502`
11. `blend_champ_bigru502`: `0.5 * control_ensemble_hgb_catboost + 0.5 * bigru_multiscale_502`

## 6. Promotion and Submission Gate

- **Primary comparison:** `blend_champ_bitcn502` vs `control_ensemble_hgb_catboost` (`0.747288`) and `control_hgb_multiscale_smooth5` (`0.743295`). All other candidates are secondary ablations and diagnostics.
- **Promotion requires:** Clear pooled F1 improvement over both controls, positive gains on all 3 folds and at least 8/10 nights without severe per-night regression, and passing independent audit of all 281,520 seconds, labels, calibration-only cutoffs, sample hashes, and synthetic unit checks.
- **Kaggle submission:** Blocked this run because live Kaggle verification is unavailable behind the Mac lock screen (unauthenticated leaderboard HTTP 404, submissions API HTTP 401, no Kaggle CLI). **ZERO submissions** will be made this run.
