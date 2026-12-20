# Approach 38 — Explicit Short-Window Onset Contrast Inputs (`enriched_v1 + past-15s delta`) for Full-Night Neural Arousal Detection

- **Date:** 2026-12-20
- **Status:** Strong exploratory lead (first Beacon neural configuration >0.80 LONO F1: `0.80195` primary, `0.80575` diagnostic; strict primary gate narrowly missed at `6/10` nights / `-0.01672` worst night due to U-Net 246-ch overfitting; no auto-promotion, ZERO Kaggle submissions)
- **Branch:** [`experiment/2026-12-20-onset-contrast-neural`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-12-20-onset-contrast-neural) (prereg `38f5966`, impl `a43efd6`, final `e59afa4`)
- **Scripts:** `experiments/onset_contrast_train.py`, `experiments/onset_contrast_eval.py`, `experiments/onset_contrast_audit.py`
- **Reports:** `reports/onset_contrast_neural/PLAN.md`, `reports/onset_contrast_neural/RESULTS.md`, `reports/onset_contrast_neural/summary.json`, `reports/onset_contrast_neural/audit.json`

## What Was Tested

Trained 52 matched full-night neural models (`TCN` `L=256` and `1D U-Net` `L=2048`, seeds `s0, s1`, 32 epochs, M1 Pro MPS, strictly 2 CPU threads, `1,547.9 s`, 0 warnings) using the exact Candidate C `BCEWithLogitsLoss(pos_weight=sqrt(neg/pos))` loss on a 246-channel input representation appending 120 strictly causal pre-`rankgauss` past-15 s onset contrasts (`M_t - mean(M_{t-15..t-1})`) to the 120 raw `enriched_v1` measurements before label-free per-night `rankgauss` normalization (+ 6 sleep-stage one-hots). Evaluated all 12 preregistered variants (5 frozen controls + 7 new variants) across all `281,520` labelled seconds under V1 (`configs/cv.json`) and LONO (`configs/lono_v1.json`).

## Key Scores (Exploratory Development Scores, 281,520 Seconds)

| Variant | V1 F1 | LONO F1 | LONO AP | LONO Short Miss (≤5 s) | LONO FA Runs | LONO Overlap FP s | Outcome |
|---|---:|---:|---:|:---:|---:|---:|---|
| `TCN_base_s01` (control) | 0.72694 | 0.77430 | 0.87325 | 66/190 | 369 | 1,003 | Matched 2-seed 126-ch control |
| `TCN_onset15_s01` | **0.75308** | **0.79414** | **0.88695** | 66/190 | 319 | 963 | **+0.01984 LONO / +0.02614 V1** (7/10 nights) |
| `UNet_base_s01` (control) | 0.71854 | 0.77421 | 0.84183 | 86/190 | 175 | 878 | Matched 2-seed 126-ch control |
| `UNet_onset15_s01` | 0.73384 | 0.76466 | 0.81413 | 87/190 | 197 | 1,039 | Regressed on LONO (-0.00955 F1, -0.02770 AP) |
| `C_pointwise` (control) | 0.72776 | 0.78703 | 0.87830 | 85/190 | 190 | 741 | Exact control (`0.00e+00`) |
| `C_infer_wake_mask` (lead ctrl) | 0.73348 | 0.79443 | 0.88379 | 85/190 | **175** | **679** | Exact control (`0.00e+00`) |
| **`C_plus_onset15_50_50_infer_wake`** (Primary) | 0.76347 | **0.80195** | **0.89346** | **69/190** | 206 | 912 | +0.00752 LONO / +0.02999 V1; gate 6/10 (-0.0167) |
| `C_replace_tcn_unet_onset15_infer_wake` (diag) | **0.76954** | **0.80575** | 0.88862 | 75/190 | 187 | 847 | +0.01132 LONO (7/10 nights) / +0.03606 V1 |
| `C_plus_onset15_50_50_exact_pr_infer_wake` (diag) | 0.76282 | 0.80402 | **0.89346** | 81/190 | 179 | 707 | Exact-PR diagnostic |

## Conclusion

Explicit pre-`rankgauss` causal 15-second onset contrasts produced the largest single-variable neural improvement since Candidate C: standalone 2-seed `TCN_onset15_s01` jumped **`+0.02614` V1** (`0.75308`) and **`+0.01984` LONO** (`0.79414`, 7/10 nights, AP `0.88695`), while `C_plus_onset15_50_50_infer_wake` (`0.80195` LONO, AP `0.89346`, V1 `0.76347`) and `C_replace_tcn_unet_onset15_infer_wake` (`0.80575` LONO, V1 `0.76954`) became the first Beacon neural configurations to exceed `0.80` LONO pooled F1. Because doubling input channels slightly overfit the 2.66M-param `1D U-Net` (`-0.00955` LONO F1), the prespecified primary missed its strict per-night gate (`6/0/4` nights, worst `-0.01672`). Independent audit passed (`max_metric_diff = 0.00e+00`, 24 CSVs, 52 models, 5/5 synthetic tests). Next: preregister a 5-seed TCN-only `enriched_onset15` upgrade keeping the stronger 126-channel baseline `1D U-Net`.
