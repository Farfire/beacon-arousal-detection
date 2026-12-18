# Approach 36 — Calibration-Only Neural Score Fusion, Multi-Checkpoint Ensembling & Light Temporal Smoothing

- **Date:** 2026-12-18
- **Status:** Dropped (primary gate failed; exploratory finding recorded, no promotion, ZERO Kaggle submissions)
- **Branch:** [`experiment/2026-12-18-neural-score-fusion`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-12-18-neural-score-fusion)
- **Scripts:** `experiments/neural_score_fusion.py`, `experiments/neural_score_fusion_audit.py`
- **Reports:** `reports/neural_score_fusion/PLAN.md`, `reports/neural_score_fusion/RESULTS.md`, `reports/neural_score_fusion/summary.json`, `reports/neural_score_fusion/audit.json`

## What Was Tested

Nine calibration-only score-fusion, multi-checkpoint (`e16+e32`), and light continuous temporal smoothing (`3 s` `[0.25, 0.50, 0.25]` and `5 s` `[0.10, 0.20, 0.40, 0.20, 0.10]`) variants on the exact frozen 5-seed Candidate C neural probability banks (`BiGRU`, `TCN`, `1D U-Net`), paired with Approach 35's zero-recalibration inference-only Wake masking under both V1 (`configs/cv.json`) and LONO (`configs/lono_v1.json`), strictly 2 CPU threads, zero retraining.

## Key Scores (Exploratory Development Scores, 281,520 Seconds)

| Variant | V1 F1 | LONO F1 | LONO AP | LONO Short Miss (≤5 s) | LONO FA Runs | Outcome |
|---|---:|---:|---:|:---:|---:|---|
| `C_pointwise` (control) | 0.72776 | 0.78703 | 0.87830 | 85/190 | 190 | Exact control (`0.00e+00`) |
| `C_infer_wake_mask` (control) | 0.73348 | 0.79443 | 0.88379 | 85/190 | 175 | Exact control (`0.00e+00`) |
| `C_temp_scaled_infer_wake` (primary) | 0.73144 | 0.79336 | **0.88901** | 85/190 | 168 | Primary gate failed (+0.00522 AP, -0.00106 F1) |
| `C_logit_mean_infer_wake` | 0.73508 | 0.78363 | 0.88714 | 80/190 | 200 | Dropped (night 3 -0.0738) |
| `C_smooth3_infer_wake` | 0.73703 | 0.79475 | 0.88343 | 90/190 | 155 | Dropped (night 6 -0.0606, +5 short misses) |
| `C_smooth5_infer_wake` | 0.75074 | 0.79270 | 0.88094 | 97/190 | 141 | Dropped (night 6 -0.0641, +12 short misses) |
| `C_ckpt_e16_e32_infer_wake` | 0.73688 | 0.79156 | 0.88411 | 89/190 | 169 | Dropped (night 6 -0.0582) |
| `C_temp_smooth3_infer_wake` | 0.73517 | **0.79647** | 0.88825 | 88/190 | 152 | Modest gain (+0.00204), +3 short misses |
| `C_temp_scaled_exact_pr_infer_wake` | 0.73945 | 0.79628 | 0.88901 | 86/190 | 173 | Below A35 `C_exact_pr_infer_wake_mask` (0.79848) |

## Conclusion

Per-architecture calibration-only temperature scaling uncovered a consistent miscalibration polarity across all 13 folds (TCN overconfident `T~1.62`, BiGRU mildly overconfident `T~1.13`, U-Net underconfident `T~0.83`), lifting LONO AP by `+0.00522` (`0.88901`) and eliminating night-6 threshold jumps when paired with 3 s smoothing (`0.79647` LONO, worst night `-0.0060`), but failed the primary F1 gate and did not surpass Approach 35's `C_infer_wake_mask` / `C_exact_pr_infer_wake_mask` cleanly enough to promote. Independent audit passed (`max_metric_diff=0.00e+00`, 18 CSVs, 5/5 synthetic tests).
