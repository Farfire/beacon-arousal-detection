# Approach 37 — Masked BCE + Soft-Dice Loss for Full-Night Neural Arousal Segmentation

- **Date:** 2026-12-19
- **Status:** Dropped (primary gate failed; exploratory finding recorded, no promotion, ZERO Kaggle submissions)
- **Branch:** [`experiment/2026-12-19-bce-dice-neural`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-12-19-bce-dice-neural) (final commit `3df9242`)
- **Scripts:** `experiments/bce_dice_train.py`, `experiments/bce_dice_eval.py`, `experiments/bce_dice_audit.py`
- **Reports:** `reports/bce_dice_neural/PLAN.md`, `reports/bce_dice_neural/RESULTS.md`, `reports/bce_dice_neural/summary.json`, `reports/bce_dice_neural/audit.json`

## What Was Tested

Trained 52 matched full-night neural models (`TCN` `L=256` and `1D U-Net` `L=2048`, `rankgauss`-normalized `enriched_v1`, seeds `s0, s1`, 32 epochs, M1 Pro MPS, strictly 2 CPU threads, `1,533.7 s` total) using a compound masked loss (`0.5 * unweighted BCE + 0.5 * batch-level masked Soft-Dice`, $\epsilon = 1.0$) across all 3 V1 folds (`configs/cv.json`, 60k sampled fit seconds) and all 10 LONO folds (`configs/lono_v1.json`, all fit seconds), then evaluated 12 preregistered variants (5 frozen controls + 7 new standalone/ensemble variants) across all `281,520` labelled seconds.

## Key Scores (Exploratory Development Scores, 281,520 Seconds)

| Variant | V1 F1 | LONO F1 | LONO AP | LONO Short Miss (≤5 s) | LONO FA Runs | LONO Overlap FP s | Outcome |
|---|---:|---:|---:|:---:|---:|---:|---|
| `TCN_bce_pwsqrt_s01` (control) | 0.72694 | 0.77430 | 0.87325 | 66/190 | 369 | 1,003 | Matched 2-seed BCE control |
| `TCN_bce_dice_s01` | 0.72877 | 0.77366 | 0.86952 | **60/190** | 425 | 882 | Lowest short misses (-12.1% ovFP, +56 FA) |
| `UNet_bce_pwsqrt_s01` (control) | 0.71854 | 0.77421 | 0.84183 | 86/190 | 175 | 878 | Matched 2-seed BCE control |
| `UNet_bce_dice_s01` | 0.68463 | 0.75300 | 0.80944 | 86/190 | 207 | 882 | Regressed sharply (-0.021 F1, -0.032 AP) |
| `C_pointwise` (control) | 0.72776 | 0.78703 | 0.87830 | 85/190 | 190 | 741 | Exact control (`0.00e+00`) |
| `C_infer_wake_mask` (lead ctrl) | 0.73348 | **0.79443** | **0.88379** | 85/190 | **175** | **679** | Exact control (`0.00e+00`) |
| **`C_plus_dice_50_50_infer_wake`** (Primary) | **0.74353** | 0.79372 | 0.88364 | 72/190 | 214 | 734 | Primary gate failed (-0.00070 LONO, 4/0/6) |
| `C_replace_tcn_unet_dice_infer_wake` | 0.73328 | 0.79171 | 0.87946 | 70/190 | 230 | 730 | Diagnostic (-15 short misses, +55 FA) |
| `C_plus_dice_50_50_exact_pr_infer_wake` | 0.74492 | 0.79058 | 0.88364 | 76/190 | 213 | 739 | Diagnostic (below A35 exact PR 0.79848) |

## Conclusion

Masked `0.5 * BCE + 0.5 * Soft-Dice` sharpened TCN boundaries (`-12.1%` overlap FP seconds) and set a new record low on short-event misses (`57/190` V1, `60/190` LONO), while primary `C_plus_dice_50_50_infer_wake` gained `+0.01005` on V1 (`0.74353`) and cut LONO short misses `85 -> 72/190`. However, Soft-Dice pushed **both** architectures toward more overconfident bimodal probabilities (LONO NLL temperature $T$: TCN `1.737 -> 2.244`, U-Net `0.902 -> 1.252`) and severely degraded `1D U-Net` (`L=2048, B=8`: `-0.02121` LONO F1, `-0.03239` LONO AP, night 6 `-0.0523`), causing the primary ensemble to miss its LONO gate (`0.79372` vs `0.79443`, 4/0/6 nights). Independent audit passed (`max_metric_diff = 0.00e+00`, 24 CSVs, 5/5 synthetic tests). Dropped; zero Kaggle submissions.
