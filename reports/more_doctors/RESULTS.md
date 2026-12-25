# Approach 41 results: more model families, onset-contrast inputs, 4 Hz inputs

**2026-12-25.** Branch `experiment/2026-12-25-more-doctors`. Plan: [PLAN.md](PLAN.md). 775 fits (5 new families and 4 existing ones, 5 seeds) on the HubIA DGX, Slurm jobs 14272 to 14274, about 58 minutes. All scores are exploratory development scores on reused nights.

**Outcome: the primary `A41_all` narrowly fails its gate.** Against the control it gains +0.00494 LONO F1 (the plan required +0.005) and +0.01017 V1 F1, raises LONO AP from 0.89590 to 0.90673 (highest so far), improves 7/10 LONO nights, worst night -0.0194. It is queued for Kaggle under the submit-often policy, not promoted.

F1 / AP per protocol. CV10 fits 9 nights and cross-fits its threshold, so it is mildly optimistic and not comparable with V1 or LONO.

| Variant | V1 | LONO | CV10 | LONO nights better | Worst LONO night | LONO short events missed |
|---|---|---|---|---:|---:|---:|
| `A40_both_temp_plugin_infer_wake` | 0.78565 / 0.87175 | 0.79669 / 0.89590 | 0.80287 / 0.89764 | 0/10 | +0.0000 | 60/190 |
| `A41_all` | 0.79582 / 0.88957 | 0.80163 / 0.90673 | 0.80682 / 0.91022 | 7/10 | -0.0194 | 53/190 |
| `A41_no_sub4` | 0.79046 / 0.87832 | 0.80139 / 0.89837 | 0.80060 / 0.90040 | 5/10 | -0.0249 | 58/190 |
| `A41_sub4_plus_control` | 0.78366 / 0.88933 | 0.79402 / 0.90721 | 0.80135 / 0.91336 | 6/10 | -0.0511 | 46/190 |
| `A41_all_platt` | 0.77809 / 0.87112 | 0.80657 / 0.89806 | 0.81180 / 0.90840 | 9/10 | -0.0803 | 82/190 |
| `A41_all_smooth3` | 0.79318 / 0.88894 | 0.80018 / 0.90451 | 0.79893 / 0.90756 | 5/10 | -0.0177 | 60/190 |
| `A41_all_raw201` | 0.76529 / 0.88957 | 0.79811 / 0.90673 | 0.81656 / 0.91022 | 6/10 | -0.0821 | 81/190 |
| `A41_all_plateau99` | 0.76855 / 0.88957 | 0.80383 / 0.90673 | 0.81857 / 0.91022 | 8/10 | -0.0821 | 81/190 |
| `A41_onset_only` | 0.79558 / 0.88805 | 0.80353 / 0.90487 | 0.79886 / 0.90886 | 6/10 | -0.0232 | 60/190 |
| `A41_all_selfthr` | 0.79998 / 0.88957 | 0.80334 / 0.90673 | 0.81020 / 0.91022 | 6/10 | -0.0541 | 53/190 |
| `only_gru_c` | 0.75639 / 0.83765 | 0.76444 / 0.86637 | 0.77500 / 0.86806 | 1/10 | -0.1037 | 62/190 |
| `only_tcn_o15` | 0.78838 / 0.87097 | 0.80335 / 0.89791 | 0.80902 / 0.90076 | 6/10 | -0.0115 | 61/190 |
| `only_tcn_o5_15` | 0.78505 / 0.86175 | 0.80354 / 0.89228 | 0.80987 / 0.89702 | 5/10 | -0.0189 | 68/190 |
| `only_unet_c` | 0.75510 / 0.83259 | 0.78214 / 0.86560 | 0.78771 / 0.87321 | 0/10 | -0.0395 | 72/190 |
| `only_gru_o15` | 0.78133 / 0.85951 | 0.78259 / 0.87823 | 0.78656 / 0.88193 | 2/10 | -0.0365 | 60/190 |
| `only_unet_o15bn` | 0.75345 / 0.82559 | 0.77650 / 0.85385 | 0.77563 / 0.86338 | 3/10 | -0.0664 | 71/190 |
| `only_conformer_o15` | 0.77771 / 0.85882 | 0.78662 / 0.87884 | 0.78459 / 0.88274 | 1/10 | -0.0291 | 56/190 |
| `only_sub4_tcn` | 0.74992 / 0.87133 | 0.76054 / 0.89057 | 0.76479 / 0.90446 | 2/10 | -0.0864 | 46/190 |
| `only_sub4_gru` | 0.75784 / 0.85366 | 0.77308 / 0.88244 | 0.78153 / 0.89688 | 3/10 | -0.0839 | 55/190 |

LONO per night:

| Night | Control | `A41_all` | Threshold |
|---:|---:|---:|---:|
| 0 | 0.8305 | 0.8147 | 0.331 |
| 1 | 0.7494 | 0.7503 | 0.390 |
| 2 | 0.7812 | 0.8032 | 0.410 |
| 3 | 0.7798 | 0.7605 | 0.396 |
| 4 | 0.6119 | 0.6714 | 0.411 |
| 5 | 0.8990 | 0.9004 | 0.399 |
| 6 | 0.7855 | 0.8100 | 0.396 |
| 7 | 0.7964 | 0.7811 | 0.412 |
| 8 | 0.8002 | 0.8150 | 0.394 |
| 9 | 0.7669 | 0.7724 | 0.441 |

## What was learned

- **4 Hz spectral input adds ranking quality.** Removing the two `sub4` models drops LONO AP from 0.90673 to 0.89837. Alone, `sub4_tcn` misses the fewest short events (46/190) but over-predicts (precision 0.657).
- **Onset contrasts help the BiGRU** (LONO 0.76444 to 0.78259, AP 0.86637 to 0.87823). The bottlenecked U-Net still trails the older U-Net on LONO (0.77650 against 0.78214).
- **The Conformer (0.78662) does not beat the TCN (0.80335).**
- **The averaged probabilities are too soft for the plug-in threshold.** LONO precision is 0.735 at recall 0.882. With 9 nights of threshold data (CV10), the 99% plateau rule gives 0.81857 against 0.80682 for plug-in.
- **Boundaries cost the most.** On CV10 predictions (1 seed), exact boundaries for detected events would lift F1 from 0.816 to 0.904; removing all false alarms, 0.864; adding all missed events, 0.859.
- **A second-stage refiner on calibration nights** gives LONO 0.80970 (secondary, added after seeing 1-seed scores).

## Checks

[audit.json](audit.json): labels re-read from `targets_train.csv`, F1 and AP recomputed with separate code (largest difference 4e-16), 281,520 seconds per variant, 775 fits with matching folds and no fit/evaluation overlap. The control reproduces Approach 40.

Limits: the gate was missed by 0.00006, which is far below night-to-night noise, so it neither proves nor rules out a real gain. The Kaggle files average 10 fold models, while their threshold comes from single-fold scores.
