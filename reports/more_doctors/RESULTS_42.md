# Approach 42 results: fused two-rate models and a raw-waveform model

**2026-12-25.** Branch `experiment/2026-12-25-more-doctors`. Plan: [PLAN_42.md](PLAN_42.md). 460 fits on the HubIA DGX (Slurm jobs 14276, 14277, 14278, 14286). Exploratory development scores on reused nights.

**Outcome: the primary `A42_all` fails its gate** (LONO F1 +0.00329 over the control, +0.005 required; 5/10 nights better). It has the best ranking quality so far: LONO AP 0.91115 against 0.89590.

F1 / AP. CV10 is mildly optimistic and not comparable with V1 or LONO.

| Variant | V1 | LONO | CV10 | LONO nights better | Worst LONO night |
|---|---|---|---|---:|---:|
| `A40_both_temp_plugin_infer_wake` | 0.78565 / 0.87175 | 0.79669 / 0.89590 | 0.80287 / 0.89764 | 0/10 | +0.0000 |
| `A41_all` | 0.79582 / 0.88957 | 0.80163 / 0.90673 | 0.80682 / 0.91022 | 7/10 | -0.0194 |
| `A42_all` | 0.79953 / 0.89787 | 0.79998 / 0.91115 | 0.80317 / 0.91501 | 5/10 | -0.0146 |
| `A42_no_raw` | 0.79717 / 0.89299 | 0.80260 / 0.90928 | 0.80240 / 0.91289 | 7/10 | -0.0211 |
| `A42_all_platt` | 0.78644 / 0.87866 | 0.81342 / 0.90424 | 0.81968 / 0.91420 | 9/10 | -0.0704 |
| `A42_all_plateau99` | 0.76736 / 0.89787 | 0.80932 / 0.91115 | 0.82470 / 0.91501 | 9/10 | -0.0614 |
| `A42_all_selfthr` | 0.80046 / 0.89787 | 0.80071 / 0.91115 | 0.79931 / 0.91501 | 6/10 | -0.0519 |
| `only_sub4_tcn` | 0.74992 / 0.87133 | 0.76054 / 0.89057 | 0.76479 / 0.90446 | 2/10 | -0.0864 |
| `only_fuse4_tcn` | 0.78323 / 0.88285 | 0.77992 / 0.89576 | 0.79151 / 0.90477 | 3/10 | -0.1050 |
| `only_fuse4_tcn_aug` | 0.73841 / 0.88008 | 0.74240 / 0.90445 | 0.74374 / 0.91213 | 1/10 | -0.1417 |
| `only_fuse4_gru` | 0.77276 / 0.86246 | 0.78759 / 0.88423 | 0.78437 / 0.89249 | 4/10 | -0.0640 |
| `only_raw_tcn` | 0.67031 / 0.75804 | 0.66280 / 0.78370 | 0.67920 / 0.80657 | 2/10 | -0.4093 |

## Post hoc calibration grid (chosen after seeing the scores above)

All models train with a loss weight of `sqrt(negatives / positives)` on arousals, which adds about `log(weight)` to their logits. Temperature scaling has no bias term, so it cannot remove that shift. `prior` subtracts it exactly; `prior+temp` then fits a temperature. `prob` averages probabilities, `logit` averages log-odds.

| Members, calibration, average, threshold | V1 | LONO | CV10 |
|---|---|---|---|
| `A42_all, temp, prob, plugin` | 0.79953 / 0.89787 | 0.79998 / 0.91115 | 0.80317 / 0.91501 |
| `A42_all, temp, logit, plugin` | 0.79995 / 0.89962 | 0.81338 / 0.91354 | 0.81146 / 0.91634 |
| `A42_all, prior, prob, plugin` | 0.78822 / 0.89778 | 0.82518 / 0.91146 | 0.82520 / 0.91575 |
| `A42_all, prior+temp, prob, plugin` | 0.78822 / 0.89918 | 0.82506 / 0.91274 | 0.82676 / 0.91681 |
| `A42_all, temp, prob, plateau99` | 0.76736 / 0.89787 | 0.80932 / 0.91115 | 0.82470 / 0.91501 |
| `A40_control, temp, prob, plugin` | 0.78565 / 0.87175 | 0.79669 / 0.89590 | 0.80287 / 0.89764 |
| `A40_control, prior+temp, prob, plugin` | 0.76390 / 0.86589 | 0.79120 / 0.89276 | 0.80003 / 0.89794 |

`prior+temp` is among the best of 96 settings (3 member sets) on LONO and CV10, but lowers V1 by about 0.011, and it hurts the older control ensemble. Treat it as a hypothesis for Kaggle, not as a validated gain. Full grid: `calgrid_v1.json`, `calgrid_lono.json`, `calgrid_cv10.json`.

## What was learned

- **Channel dropout improves ranking:** `fuse4_tcn_aug` against `fuse4_tcn`, LONO AP 0.90445 against 0.89576, CV10 AP 0.91213 against 0.90477; V1 AP is slightly lower (0.88008 against 0.88285). It makes the model over-predict (LONO precision 0.610), so its probabilities need a bias correction. Approach 43 tests dropout on the other models.
- **The raw-waveform model is weak** (LONO F1 0.66280, AP 0.78370), yet including it raises the ensemble's LONO AP from 0.90928 to 0.91115.
- **Fusing 4 Hz and 1 Hz inputs** beats 4 Hz alone on LONO (AP 0.89576 against 0.89057).

## Checks

[audit_42.json](audit_42.json): 460 fits, matching folds, metrics recomputed with separate code (largest difference 4e-16). Two workers ran out of memory on a 10 GB slice; their two unfinished fits were rerun. The calibration grid is not covered by this audit.
