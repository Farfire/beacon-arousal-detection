# Approach 43 results: channel dropout and loss-weight correction

**2026-12-25.** Branch `experiment/2026-12-25-more-doctors`. Plan: [PLAN_43.md](PLAN_43.md). 460 fits on the HubIA DGX (Slurm jobs 14287, 14288). Exploratory development scores on reused nights.

**Outcome: the preregistered primary fails; a 17-model mix is the best local candidate so far.**

- **Primary `A43_aug`** (channel-dropout models only, temperature scaling): V1 F1 0.74630, LONO 0.74214. It over-predicts heavily (LONO precision 0.607).
- **Preregistered secondary `A43_plus`** (half `A42_all`, half `A43_aug`; `prior+temp`; probability average): V1 0.81314, LONO 0.81341, against 0.78565 and 0.79669 for the control.
- **Same mix, averaging log-odds** (post hoc choice): V1 **0.80968**, LONO **0.82979** (AP 0.91740). Better than the control on 9/10 V1 nights (worst -0.009) and 10/10 LONO nights (worst +0.014).

`prior` undoes the training loss weight on each model's logit; `prior+temp` then fits a temperature on calibration nights. F1 / AP; CV10 is mildly optimistic.

| Members, calibration, average, threshold | V1 | LONO | CV10 |
|---|---|---|---|
| `A43_plus, temp, prob, plugin` | 0.77541 / 0.90256 | 0.77888 / 0.91642 | 0.77756 / 0.92038 |
| `A43_plus, prior+temp, prob, plugin` | 0.81314 / 0.90373 | 0.81341 / 0.91745 | 0.82242 / 0.92135 |
| `A43_plus, prior+temp, logit, plugin` | 0.80968 / 0.90374 | 0.82979 / 0.91740 | 0.82661 / 0.92130 |
| `A43_plus, prior, prob, plugin` | 0.81200 / 0.90238 | 0.82856 / 0.91603 | 0.82552 / 0.92071 |
| `A43_plus, temp, prob, plateau99` | 0.78585 / 0.90256 | 0.80707 / 0.91642 | 0.82509 / 0.92038 |
| `A43_aug, prior+temp, prob, plugin` | 0.79833 / 0.89660 | 0.80875 / 0.91252 | 0.80885 / 0.91717 |
| `A42_all, prior+temp, prob, plugin` | 0.78822 / 0.89918 | 0.82506 / 0.91274 | 0.82676 / 0.91681 |
| `A40_both_temp_plugin_infer_wake` | 0.78565 / 0.87175 | 0.79669 / 0.89590 | 0.80287 / 0.89764 |

Channel dropout, each model with temperature scaling only:

| Model | V1 | LONO | CV10 |
|---|---|---|---|
| `only_tcn_o15` | 0.78838 / 0.87097 | 0.80335 / 0.89791 | 0.80902 / 0.90076 |
| `only_tcn_o15_aug` | 0.77468 / 0.88093 | 0.77108 / 0.90049 | 0.77061 / 0.90155 |
| `only_sub4_tcn` | 0.74992 / 0.87133 | 0.76054 / 0.89057 | 0.76479 / 0.90446 |
| `only_sub4_tcn_aug` | 0.71187 / 0.87014 | 0.72209 / 0.89534 | 0.72706 / 0.90719 |
| `only_fuse4_tcn` | 0.78323 / 0.88285 | 0.77992 / 0.89576 | 0.79151 / 0.90477 |
| `only_fuse4_tcn_aug` | 0.73841 / 0.88008 | 0.74240 / 0.90445 | 0.74374 / 0.91213 |
| `only_fuse4_tcn_aug30` | 0.70961 / 0.87962 | 0.71467 / 0.90146 | 0.72652 / 0.90864 |
| `only_fuse4_gru` | 0.77276 / 0.86246 | 0.78759 / 0.88423 | 0.78437 / 0.89249 |
| `only_fuse4_gru_aug` | 0.73175 / 0.87395 | 0.76288 / 0.89034 | 0.75606 / 0.89997 |

Per night, control against `A43_plus, prior+temp, logit, plugin`:

| Night | V1 control | V1 new | LONO control | LONO new |
|---:|---:|---:|---:|---:|
| 0 | 0.8080 | 0.8399 | 0.8305 | 0.8611 |
| 1 | 0.7949 | 0.8216 | 0.7494 | 0.8324 |
| 2 | 0.7496 | 0.7631 | 0.7812 | 0.8010 |
| 3 | 0.7080 | 0.7571 | 0.7798 | 0.8185 |
| 4 | 0.6568 | 0.6789 | 0.6119 | 0.6546 |
| 5 | 0.8762 | 0.9068 | 0.8990 | 0.9253 |
| 6 | 0.7835 | 0.8028 | 0.7855 | 0.8069 |
| 7 | 0.8004 | 0.8143 | 0.7964 | 0.8274 |
| 8 | 0.8568 | 0.8601 | 0.8002 | 0.8531 |
| 9 | 0.7367 | 0.7279 | 0.7669 | 0.7809 |

## What was learned

- **The calibration fix is what turns better ranking into better F1.** For the same 17-model mix, plug-in LONO F1 goes from 0.77890 (temperature only, probability average) to 0.81341 with the loss-weight correction, and 0.82979 when log-odds are averaged.
- **Channel dropout raises LONO AP for all four models** (by 0.002 to 0.009). A rate of 0.30 is not better than 0.15.
- **Gains are flattening:** 17 models reach CV10 AP 0.921, against 0.915 for 13. Event boundaries remain the largest loss.

## Checks and limits

[audit_43.json](audit_43.json): 460 fits, matching folds, metrics recomputed (largest difference 4e-16). [recheck_43.json](recheck_43.json): the log-odds result recomputed from saved predictions with separate code, identical on V1 and LONO. The averaging choice was made after seeing a grid of 96 settings on these same 10 nights, so expect some optimism.
