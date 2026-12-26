# Kaggle Submission Waiting List (`TO_TEST.md`)

Prioritized queue of promising, locally validated candidates ready to submit on Kaggle as soon as daily quota resets (**aim to use the whole live quota every day**: 5 per day when checked on 2026-12-25).

## How agents use this file

1. **At the start of any Beacon session or scheduled run**, check the live Kaggle quota with the `kaggle` command line (see "Kaggle access" in `AGENTS.md`).
2. **When quota is available (> 0 remaining)** and candidates below are marked **READY** (with verified 145,260-row CSV, exact `sample.csv` order, finite 0/1, SHA-256), submit the highest-priority candidates without hesitating (up to the remaining live quota).
3. **Who qualifies for this queue:** Any distinct candidate with a checked CSV and an idea worth testing, even below our best local score. Closeness to our best local V1 or LONO F1 (~5%), or a new AP, per-night or short-event record, raises its priority.
4. **Right after Kaggle finishes scoring each upload:** remove it from `Ready to Submit`, append the verified entry to `logs/submissions.jsonl`, update `KAGGLE_LEADERBOARD.md`, and push to `main`.

## Ready to Submit (Next Quota Window: resets 2026-12-27 01:00 CET)

| Priority | Candidate | CSV Path (local, git-ignored) | Local V1 / LONO F1 (AP) | Why test on Kaggle | Status |
|---:|---|---|---:|---|---|
| 1 | `A45_full25_logit` (Approach 45, 5 seeds) | `artifacts/kaggle_candidates_2026-12-26_a45/submission_A45_full25_logit.csv` (`sha256: 23564d623869…`) | `0.82154` / `0.84135` (`0.9266`) | best local mix, success rule passed; does the pretrained model transfer? thr 0.341, 2.82% positive | READY (built) |
| 2 | `A45_ftfuse100_prob` (Approach 45, 5 seeds) | `artifacts/kaggle_candidates_2026-12-26_a45/submission_A45_ftfuse100_prob.csv` (`sha256: 17c61e9b0fbb…`) | `0.80794` / `0.82173` (`0.9205`) | the pretrained model alone, a different kind of model; candidate for a differently built second final pick; thr 0.583, 2.45% positive | READY (built) |
| 3 | `A45_full25_prob` (Approach 45, 5 seeds) | `artifacts/kaggle_candidates_2026-12-26_a45/submission_A45_full25_prob.csv` (`sha256: 31211b1c1324…`) | `0.82286` / `0.83820` (`0.9256`) | best V1 F1; same averaging as our 0.84543; thr 0.380, 2.83% positive | READY (built) |
| 4 | `A45_full50_prob` (Approach 45, 5 seeds) | `artifacts/kaggle_candidates_2026-12-26_a45/submission_A45_full50_prob.csv` (`sha256: 78b902ebb7a1…`) | `0.81887` / `0.84253` (`0.9276`) | best LONO F1: half pretrained model, averaged probabilities; thr 0.340, 2.85% positive | READY (built) |
| 5 | `A41_all_selfthr` (Approach 41) | `artifacts/kaggle_candidates_2026-12-25_a41/submission_A41_all_selfthr_cv10.csv` (`sha256: 98b8ef2e78f6…`) | `0.79998` / `0.80334` (`0.9067`) | threshold set from the test nights' own probabilities, no labels; thr 0.470, 2.98% positive | READY (built) |
| 6 | `A45_frozen25_logit` (Approach 45) | `artifacts/kaggle_candidates_2026-12-26_a45/submission_A45_frozen25_logit_cv10.csv` (`sha256: 275a136fab00…`) | `0.81976` / `0.83860` (`0.9233`) | best local candidate: 25% pretrained model; thr 0.331, 2.80% positive | READY (built) |
| 7 | `A45_frozen25_prob` (Approach 45) | `artifacts/kaggle_candidates_2026-12-26_a45/submission_A45_frozen25_prob_cv10.csv` (`sha256: a0b7a9fb1e9d…`) | `0.81852` / `0.83454` (`0.9214`) | same mix, probability average, the recipe of our 0.84543; thr 0.367, 2.82% positive | READY (built) |
| 8 | `A45_frozen50_logit` (Approach 45) | `artifacts/kaggle_candidates_2026-12-26_a45/submission_A45_frozen50_logit_cv10.csv` (`sha256: d265a213e741…`) | `0.78794` / `0.82549` (`0.9193`) | half pretrained model; thr 0.507, 2.38% positive | READY (built) |
| 9 | `A43_plus, prior+temp, prob, plugin` (Approach 43) | `artifacts/kaggle_candidates_2026-12-25_a41/submission_A43_plus_prior-temp_prob_plugin_cv10.csv` (`sha256: 17273b3eb6b6…`) | `0.81314` / `0.81341` (`0.9175`) | preregistered version of the mix; thr 0.421, 2.81% positive | READY (built) |
| 10 | `A42_all, temp, prob, plateau99` (Approach 42) | `artifacts/kaggle_candidates_2026-12-25_a41/submission_A42_all_temp_prob_plateau99_cv10.csv` (`sha256: 47aeb63bbec6…`) | `0.76736` / `0.80932` (`0.9112`) | stricter threshold from 10 nights; CV10 F1 0.82470, better on 10/10 nights; thr 0.623, 2.57% positive | READY (built) |
| 11 | `A42_all, temp, prob, plugin` (Approach 42) | `artifacts/kaggle_candidates_2026-12-25_a41/submission_A42_all_temp_prob_plugin_cv10.csv` (`sha256: 3fd8a6a42b05…`) | `0.79953` / `0.79998` (`0.9112`) | preregistered Approach 42 primary; thr 0.408, 3.19% positive | READY (built) |
| 12 | `A41_all_plateau99` (Approach 41) | `artifacts/kaggle_candidates_2026-12-25_a41/submission_A41_all_plateau99_cv10.csv` (`sha256: b1944d46a499…`) | `0.76855` / `0.80383` (`0.9067`) | same scores, stricter threshold from 10 nights; best CV10 F1 (0.81857); thr 0.614, 2.62% positive | READY (built) |
| 13 | `A41_all_platt` (Approach 41) | `artifacts/kaggle_candidates_2026-12-25_a41/submission_A41_all_platt_cv10.csv` (`sha256: 4b4ef4cca96d…`) | `0.77809` / `0.80657` (`0.8981`) | temperature + bias calibration; thr 0.346, 2.83% positive | READY (built) |
| 14 | `C_exact_pr_infer_wake_mask` (Approach 35) | `artifacts/kaggle_candidates_2026-12-25/submission_4_C_exact_pr_infer_wake_mask.csv` (`sha256: dcdc4034b616…`) | `0.74159` / `0.79848` (`0.8838`) | Built & verified; tests exact-PR + Wake mask on baseline Candidate C (`thr=0.72252`, `2.53%` pos) | READY (built) |

## Queued to Build & Validate Next (Add Here When Locally Audited)

| Priority | Candidate Idea | Target Mechanism | Notes |
|---:|---|---|---|
| 1 | **Event start/end outputs or boundary-aware loss** | Boundaries are the largest F1 loss (0.816 to 0.904 if exact) | Needs a new preregistered plan |
| 2 | **Pretrained EEG or spectrogram encoder** (DINOv2 reached V1 0.7987 in Approach 26) | A model family unlike the current 17 | Check licence and overlap first |
| 3 | **Calibrated weighted ensemble + light 3 s smoothing + plug-in EF1** | Higher weight on `TCN_onset15` (`0.8919` standalone AP) + boundary smoothing | Targets `1,161` LONO overlap FP seconds |
