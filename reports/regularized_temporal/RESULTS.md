# Results: Regularized BiTCN with Calibration-Only Temperature Scaling

**Date:** 2026-12-02. **Branch:** `experiment/2026-12-02-regularized-temporal`. **Protocol:** unchanged V1 `configs/cv.json` (SHA-256 `9d5825f10315fc6dee6042eec354459c468b4706ac883f555a2a476ab05e0c15`); CPU only, two threads. **Decision:** no promotion and zero Kaggle submissions. The prespecified champion blend reached pooled F1 `0.740371`, below the matched local champion `0.747288`; AP also fell from `0.846310` to `0.830604`.

## Aggregate metrics

Scores are exploratory development results on the reused V1 nights. AP (average precision) measures ranking quality over thresholds. The combined score candidate is the fixed 0.5/0.5 probability average of the V1 local champion ensemble and temperature-scaled BiTCN.

| Candidate | Pooled F1 | Precision | Recall | AP | Fold F1 `[0,1,2]` | Fold precision `[0,1,2]` | Fold recall `[0,1,2]` | Fold AP `[0,1,2]` | Calibration cutoffs `[0,1,2]` |
|---|---:|---:|---:|---:|---|---|---|---|---|
| `control_hgb_multiscale_smooth5` | 0.743295 | 0.826363 | 0.675402 | 0.841044 | `[0.7231,0.7554,0.7651]` | `[0.8439,0.7476,0.8479]` | `[0.6326,0.7633,0.6971]` | `[0.8393,0.8439,0.8596]` | `[0.5848,0.5749,0.5621]` |
| `control_catboost_depth6` | 0.741658 | 0.715682 | 0.769591 | 0.842440 | `[0.7535,0.6759,0.7671]` | `[0.7376,0.5341,0.8484]` | `[0.7702,0.9203,0.7000]` | `[0.8362,0.8517,0.8602]` | `[0.5246,0.3436,0.5756]` |
| `control_ensemble_hgb_catboost` | **0.747288** | **0.822733** | 0.684517 | **0.846310** | `[0.7246,0.7587,0.7730]` | `[0.8343,0.7457,0.8510]` | `[0.6405,0.7721,0.7081]` | `[0.8432,0.8510,0.8630]` | `[0.6138,0.5774,0.5634]` |
| `bitcn_regularized_raw` | 0.653825 | 0.642055 | 0.666034 | 0.673425 | `[0.6153,0.6110,0.7190]` | `[0.7014,0.5223,0.6502]` | `[0.5481,0.7359,0.8042]` | `[0.6892,0.6627,0.7953]` | `[0.2640,0.2449,0.4041]` |
| `bitcn_regularized_temp` | 0.653825 | 0.642055 | 0.666034 | 0.673214 | `[0.6153,0.6110,0.7190]` | `[0.7014,0.5223,0.6502]` | `[0.5481,0.7359,0.8042]` | `[0.6892,0.6627,0.7953]` | `[0.2456,0.2382,0.4113]` |
| `blend_champ_regularized_temp` *(primary)* | 0.740371 | 0.690354 | **0.798202** | 0.830604 | `[0.7592,0.6738,0.7526]` | `[0.7857,0.5428,0.6756]` | `[0.7344,0.8881,0.8493]` | `[0.8540,0.8340,0.8667]` | `[0.3377,0.2744,0.3387]` |

The primary blend improved fold 0 by `+0.034545` F1 but regressed folds 1 and 2 by `-0.084909` and `-0.020460`. It improved 6/10 nights and regressed 4/10; the largest losses were night 1 (`-0.224278` F1) and night 8 (`-0.092721`). Its precision fell `0.132379` while recall rose `0.113685` versus the matched champion. This is not a robust improvement.

## Per-night metrics: primary blend vs matched local champion

| Night | Fold | Champion F1 | P | R | AP | Primary F1 | P | R | AP | F1 delta |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0.743075 | 0.840251 | 0.666046 | 0.858278 | 0.787214 | 0.794937 | 0.779640 | 0.874599 | +0.044139 |
| 1 | 1 | 0.834375 | 0.792285 | 0.881188 | 0.921148 | 0.610097 | 0.452229 | 0.937294 | 0.831788 | -0.224278 |
| 2 | 2 | 0.661731 | 0.835971 | 0.547597 | 0.773587 | 0.724201 | 0.702391 | 0.747408 | 0.779833 | +0.062470 |
| 3 | 0 | 0.657604 | 0.885584 | 0.522973 | 0.819942 | 0.719713 | 0.766412 | 0.678378 | 0.827291 | +0.062109 |
| 4 | 1 | 0.636971 | 0.694175 | 0.588477 | 0.733242 | 0.647699 | 0.545839 | 0.796296 | 0.779928 | +0.010728 |
| 5 | 2 | 0.837324 | 0.934247 | 0.758621 | 0.937198 | 0.800203 | 0.735322 | 0.877642 | 0.923716 | -0.037121 |
| 6 | 0 | 0.730337 | 0.784587 | 0.683104 | 0.838757 | 0.733081 | 0.763573 | 0.704931 | 0.837001 | +0.002744 |
| 7 | 1 | 0.820202 | 0.756052 | 0.896247 | 0.919203 | 0.752613 | 0.621583 | 0.953642 | 0.910404 | -0.067589 |
| 8 | 2 | 0.829299 | 0.791469 | 0.870926 | 0.909964 | 0.736578 | 0.598695 | 0.956975 | 0.927255 | -0.092721 |
| 9 | 0 | 0.746479 | 0.938053 | 0.619883 | 0.877293 | 0.802508 | 0.864865 | 0.748538 | 0.869325 | +0.056029 |
## Method and outcome

The primary BiTCN had 502 `multiscale_v1` features; a 32-wide hidden representation, per-timestep `LayerNorm`, dilations `(1,2,4,8)`, kernel 5, dropout 0.35, 7 epochs, AdamW (`lr=1e-3`, `weight_decay=1e-2`), cosine learning-rate schedule, gradient clipping at 5, and unweighted `BCEWithLogitsLoss`. It used 512-second core chunks with 64-second halos. For each fold, the scaler was fit on the exact 60,000 uniformly sampled fit seconds only; labels outside these sample indices had zero loss contribution. Fit seeds were `42+fold`; fit positive counts were 1,298, 2,177, and 1,825. Per-night label-free median/IQR normalization and offline ±60 s context were unchanged and confined to each recording.

Temperature scaling fits one positive scalar `T` by minimizing calibration-night binary log loss on the neural logits (`z/T`), then the shared 201-quantile cutoff grid is selected on that same calibration night using `>=`. Fitted temperatures were `[0.913997, 0.968438, 1.082823]`; resulting neural cutoffs were `[0.245635, 0.238214, 0.411287]`. A monotone scaling did not alter standalone F1; it slightly changed AP from `0.673425` to `0.673214`. The fixed champion blend performed worse in pooled F1 and AP, despite improved recall.

The three matched controls reproduced their historical V1 scores exactly. No fit warnings occurred. Runtimes were 52.4 s HGB, 115.72 s CatBoost, 86.14 s raw BiTCN, 85.71 s temperature-scaled BiTCN, and 2.01 s for each score blend. Versions: Python 3.10.11, NumPy 2.2.6, SciPy 1.13.1, scikit-learn 1.7.2, CatBoost 1.2.10, PyTorch 2.14.1.

## Independent audit

`experiments/regularized_temporal_audit.py` recomputed the calibration-only 201-quantile cutoffs, validation labels and pooled/fold metrics from saved predictions and score banks. It verified all 281,520 validation seconds, 7,899 positives, unique night/second rows, binary decisions, finite scores, exact V1 whole-night separation, the 60,000 sampled-index hashes for every BiTCN fold, and no fit warnings. The audit passed. Full predictions, score banks, and checkpoints remain local and git-ignored; aggregate JSON and audit are committed. Protocol and prediction hashes are in `audit.json`.

## Live Kaggle and next steps

No candidate passed the submission gate, so no upload was made. Live history, rank, quota, and reset must be refreshed before a later submission decision. The public best `0.74500` is a historical value last verified on 2026-11-27, not a live check for this run. The next research hypothesis should compare fit-night-standardized logit blending with the current champion using a fixed blend weight and calibration-only threshold selection; retain the raw score banks and predeclare the exact standardization and blend before fitting. Treat that as untested.

Live verification was attempted on 2026-12-02: the browser access host was unavailable, no Kaggle CLI was installed, the unauthenticated leaderboard request returned HTTP 404, and the submissions-history API returned HTTP 401 (`Unauthenticated`). Therefore current rank, submission history, quota, and reset notice remain unverified; the prior `0.74500` public score is historical only.
