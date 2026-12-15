# Approach 34: Post-Threshold Wake Gating and Calibration Grid Resolution on Frozen Candidate C

**Date:** 2026-12-15  
**Status:** Exploratory; not promoted (Candidate C retained at `0.75953` public F1; zero Kaggle submissions)  
**Code branch:** [`experiment/2026-12-15-wake-postmask-calibration`](https://github.com/Farfire/beacon-arousal-detection/tree/d60f133305e4eef493c9fcfb1820f059475b7fa6) (preregistration `ed9cbff`, final `d60f133`)  
**Reports:** [PLAN.md](../../reports/wake_postmask/PLAN.md) · [RESULTS.md](../../reports/wake_postmask/RESULTS.md) · [summary.json](../../reports/wake_postmask/summary.json) · [audit.json](../../reports/wake_postmask/audit.json)

## What was tested
Seven prespecified calibration-only variants on the exact frozen 5-seed probability banks of neural-only Candidate C (Approach 31), with zero retraining and strictly calibration-only threshold selection:
1. `C_pointwise` (matched control, reproducing Candidate C to `0.00e+00` delta)
2. `C_pre_wake_mask` (Approach 33 baseline, zeroing Wake scores before computing the 201-quantile grid, reproduced to `0.00e+00` delta)
3. `C_post_wake_mask` (**primary**: exact shared 201-quantile grid on unmasked scores + post-threshold Wake mask `(score >= t) & (stage != Wake)`)
4. `C_nonwake_grid_wake_mask` (201-quantile grid on non-Wake calibration seconds + post-threshold Wake mask)
5. `C_exact_pr_pointwise` (exact calibration-only F1 threshold over all unique scores, no Wake mask)
6. `C_exact_pr_wake_mask` (exact calibration-only F1 threshold over all unique non-Wake scores + post-threshold Wake mask)
7. `C_post_wake_gap1` (unmasked 201-quantile grid + post-threshold Wake mask + non-Wake 1-second gap closure, no `min_dur = 3` drop)

## Validation protocol and scores
Evaluated on both `configs/cv.json` (V1, 3 folds) and `configs/lono_v1.json` (LONO, 10 folds) across all 281,520 labelled seconds:
- **Control `C_pointwise`:** V1 `0.72776` (AP `0.85182`) · LONO `0.78703` (AP `0.87830`)
- **Primary `C_post_wake_mask`:** V1 `0.73348` (`+0.00571`, 6/10 improved, 0/10 regressed) · LONO `0.78356` (`-0.00347`, 6/10 improved, 2 tied, 2 regressed; night 3 `-0.0653`)
- **Exact PR without Wake mask `C_exact_pr_pointwise`:** V1 `0.73624` (`+0.00847`, 6/10) · LONO `0.79140` (`+0.00437`, 4/10)
- **Non-Wake 201-quantile grid `C_nonwake_grid_wake_mask`:** V1 `0.73500` · LONO `0.78968` (4/10 improved, night 3 `-0.0519`)

## Outcome
**Not promoted.** Falsified Approach 33's hypothesis that 201-quantile grid collapse caused the LONO night-3 drop: removing Wake false positives *during calibration* raised fold-3 calibration-band precision from `35.5%` to `48.6%` (`79` Wake FPs removed), pulling the threshold down from `0.4215` to `0.1788` and adding `+254` non-Wake false positives on night 3 (`13.6%` band precision). On all folds where the threshold stayed unchanged (3/3 V1, 8/10 LONO), Wake masking had zero regressions and gained up to `+0.0452`. Independent audit passed (`max_metric_diff = 0.00e+00`, 5/5 synthetic tests).

## Scripts
- `experiments/wake_postmask.py` (on branch `experiment/2026-12-15-wake-postmask-calibration`)
- `experiments/wake_postmask_audit.py` (on branch `experiment/2026-12-15-wake-postmask-calibration`)
