# Kaggle Leaderboard — Fabian's Submitted Solutions

Live mirror of **Fabian's (`FARFIRE`) verified submissions** on the [Beacon Biosignals Arousal Detection Challenge 2026](https://www.kaggle.com/competitions/beacon-biosignals-arousal-detection-challenge-2026). Keep this table synced with `logs/submissions.jsonl` immediately after every upload.

- **Current public best:** **`0.84543`** (`A43_plus, prior, prob, plugin`, 2026-12-26)
- **Last live Kaggle check:** 2026-12-26 01:06 CET (all 5 uploads of the day used; next reset 2026-12-27 01:00 CET)
- **Public leaderboard (context only, 2026-12-26 10:10 CET):** we are **26th of 60**. #1 `0.89843`, #2 `0.88907`, #3 `0.88437`; the top 10 starts at `0.86766`. The public score covers 2 nights; the final ranking uses 3 others.

## Ranked Submissions (Best Public F1 First)

| Rank | Public F1 | Date | Filename | Model / Recipe | Local V1 F1 | Local LONO F1 | Branch / Commit |
|---:|---:|---|---|---|---:|---:|---|
| 1 | 0.84543 | 2026-12-26 | `submission_A43_plus_prior_prob_plugin_cv10.csv` | Approach 43: `A43_plus, prior, prob, plugin` | 0.81200 | 0.82856 | `experiment/2026-12-25-more-doctors` |
| 2 | 0.83808 | 2026-12-26 | `submission_A43_plus_prior-temp_logit_plugin_cv10.csv` | Approach 43: `A43_plus, prior+temp, logit, plugin` | 0.80968 | 0.82979 | `experiment/2026-12-25-more-doctors` |
| 3 | 0.83232 | 2026-12-26 | `submission_A42_all_temp_logit_plugin_cv10.csv` | Approach 42: `A42_all, temp, logit, plugin` | 0.79995 | 0.81338 | `experiment/2026-12-25-more-doctors` |
| 4 | 0.82093 | 2026-12-26 | `submission_A42_all_prior-temp_prob_plugin_cv10.csv` | Approach 42: `A42_all, prior+temp, prob, plugin` | 0.78822 | 0.82506 | `experiment/2026-12-25-more-doctors` |
| 5 | 0.80797 | 2026-12-26 | `submission_A41_all_cv10.csv` | Approach 41: `A41_all` | 0.79582 | 0.80163 | `experiment/2026-12-25-more-doctors` |
| 6 | 0.79292 | 2026-12-25 | `submission_6_A40_both_temp_plugin_infer_wake.csv` | `1/3 GRU_C + 1/6 TCN_onset15 + 1/6 TCN_onset5_15 + 1/3 UNet_C`, per-arch NLL temp scaling + plug-in EF1 (`thr=0.36915`) + infer Wake mask | 0.78565 | 0.79669 | `experiment/2026-12-25-calib-stabilization` (`c415f10`) |
| 7 | 0.79206 | 2026-12-25 | `submission_5_A40_onset15_temp_plugin_infer_wake.csv` | `1/3 GRU_C + 1/3 TCN_onset15 + 1/3 UNet_C`, per-arch NLL temp scaling + plug-in EF1 (`thr=0.37922`) + infer Wake mask | 0.78606 | 0.80073 | `experiment/2026-12-25-calib-stabilization` (`c415f10`) |
| 8 | 0.76003 | 2026-12-25 | `submission_1_C_infer_wake_mask.csv` | Candidate C + zero-recalibration inference-only Wake mask (`thr=0.62153`) | 0.73348 | 0.79443 | `experiment/2026-12-25-calib-stabilization` (`c415f10`) |
| 9 | 0.75953 | 2026-12-12 | `submission_C_neural_only.csv` | Candidate C: 5-seed `BiGRU + TCN + 1D U-Net` on `rankgauss` `enriched_v1` | 0.72776 | 0.78703 | `experiment/2026-12-11-fullnight-neural` (`b5af0ef`) |
| 10 | 0.74500 | 2026-11-15 | `submission_multiscale_7433.csv` | Standalone multiscale HGB (`502` features, 5 s smoothing) | 0.74330 | — | `experiment/2026-11-14-multiscale` (`8b6f547`) |
| 11 | 0.74491 | 2026-12-25 | `submission_3_A40_onset15_plateau99_infer_wake.csv` | `GRU_C + TCN_onset15 + UNet_C`, `plateau99` (`thr=0.62898`) + infer Wake mask | 0.75745 | 0.80207 | `experiment/2026-12-25-calib-stabilization` (`c415f10`) |
| 12 | 0.74355 | 2026-12-25 | `submission_2_A40_both_plateau99_infer_wake.csv` | `GRU_C + TCN_onset15 + TCN_onset5_15 + UNet_C`, `plateau99` (`thr=0.62351`) + infer Wake mask | 0.76519 | 0.80209 | `experiment/2026-12-25-calib-stabilization` (`c415f10`) |
| 13 | 0.73846 | 2026-12-12 | `submission_F_allfit_champion_plus_neural.csv` | All-fit-seconds HGB + CatBoost + Candidate C neural ensemble | 0.77538 | 0.78525 | `experiment/2026-12-11-fullnight-neural` (`b5af0ef`) |
| 14 | 0.73153 | 2026-12-12 | `submission_D_hgb_plus_neural_e64.csv` | HGB + 64-epoch 2-seed neural ensemble | 0.77097 | 0.79261 | `experiment/2026-12-11-fullnight-neural` (`b5af0ef`) |
| 15 | 0.72714 | 2026-12-12 | `submission.csv` | Tree champion (HGB + CatBoost) + Candidate C neural ensemble (50/50) | 0.76840 | 0.78520 | `experiment/2026-12-11-fullnight-neural` (`cb75444`) |
| 16 | 0.71986 | 2026-12-12 | `submission_B_hgb_plus_neural.csv` | HGB + Candidate C neural ensemble (50/50) | 0.76557 | 0.78723 | `experiment/2026-12-11-fullnight-neural` (`b5af0ef`) |
| 17 | 0.65459 | 2026-11-15 | `submission_ensemble_7473.csv` | Equal-weight HGB + CatBoost depth-6 (`502` multiscale features) | 0.74729 | — | `experiment/2026-11-15-normalized-catboost` (`0c5f3cc`) |
| 18 | 0.60577 | 2026-11-14 | `submission_selected.csv` | Contextual HGB (72 features + stages + 30 s context) | 0.58007 | — | `main` (`f7e048b`) |
| 19 | 0.16500 | 2026-11-14 | `submission_fabian_rf.csv` | Initial 100-tree Random Forest baseline (72 features) | n/a | — | `baseline` |

## Key Pattern Observed (Do Not Tune on Kaggle)

- **Calibrated plug-in expected-F1 (`thr ~ 0.37`, `~3.2%` positives)** jumped **`+0.049`** over empirical 2-night `plateau99` (`thr ~ 0.62`, `~2.66%` positives) on the exact same ensemble (`0.79292` vs `0.74355`), and **`+0.03339`** over Candidate C (`0.75953`).
- Always verify every new submission on `KAGGLE_LEADERBOARD.md` + `logs/submissions.jsonl` immediately after Kaggle finishes scoring.
