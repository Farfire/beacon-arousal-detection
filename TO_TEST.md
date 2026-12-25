# Kaggle Submission Waiting List (`TO_TEST.md`)

Prioritized queue of promising, locally validated candidates ready to submit on Kaggle as soon as daily quota resets (**aim to use the whole live quota every day**: 5 per day when checked on 2026-12-25).

## How agents use this file

1. **At the start of any Beacon session or scheduled run**, check live Kaggle quota in Chrome (`Default` profile, Bookmark Bar -> `Kaggle`, via focus-safe AppleScript/JS per `computer-control` skill).
2. **When quota is available (> 0 remaining)** and candidates below are marked **READY** (with verified 145,260-row CSV, exact `sample.csv` order, finite 0/1, SHA-256), submit the highest-priority candidates without hesitating (up to the remaining live quota).
3. **Who qualifies for this queue:** Any distinct candidate with a checked CSV and an idea worth testing, even below our best local score. Closeness to our best local V1 or LONO F1 (~5%), or a new AP, per-night or short-event record, raises its priority.
4. **Right after Kaggle finishes scoring each upload:** remove it from `Ready to Submit`, append the verified entry to `logs/submissions.jsonl`, update `KAGGLE_LEADERBOARD.md`, and push to `main`.

## Ready to Submit (Next Quota Window — Resets ~2026-12-26 01:10 CET)

| Priority | Candidate | CSV Path (local, git-ignored) | Local V1 / LONO F1 (AP) | Why test on Kaggle | Status |
|---:|---|---|---:|---|---|
| 1 | `A42_all, prior+temp, prob, plugin` (Approach 42) | `artifacts/kaggle_candidates_2026-12-25_a41/submission_A42_all_prior-temp_prob_plugin_cv10.csv` (`sha256: b251edb31caf…`) | `0.78822` / `0.82506` (`0.9127`) | 13 models, loss-weight correction; best LONO F1 (post hoc); thr 0.328, 2.80% positive | READY (built) |
| 2 | `A42_all, temp, logit, plugin` (Approach 42) | `artifacts/kaggle_candidates_2026-12-25_a41/submission_A42_all_temp_logit_plugin_cv10.csv` (`sha256: 1716d81e6bf6…`) | `0.79995` / `0.81338` (`0.9135`) | log-odds average; best balance of V1 and LONO; thr 0.362, 3.18% positive | READY (built) |
| 3 | `A41_all` (Approach 41) | `artifacts/kaggle_candidates_2026-12-25_a41/submission_A41_all_cv10.csv` (`sha256: bd3118a51dae…`) | `0.79582` / `0.80163` (`0.9067`) | 9 families, plug-in threshold (same rule as our 0.79292 best); thr 0.372, 3.22% positive | READY (built) |
| 4 | `A42_all, temp, prob, plateau99` (Approach 42) | `artifacts/kaggle_candidates_2026-12-25_a41/submission_A42_all_temp_prob_plateau99_cv10.csv` (`sha256: 47aeb63bbec6…`) | `0.76736` / `0.80932` (`0.9112`) | stricter threshold from 10 nights; CV10 F1 0.82470, better on 10/10 nights; thr 0.623, 2.57% positive | READY (built) |
| 5 | `A42_all, temp, prob, plugin` (Approach 42) | `artifacts/kaggle_candidates_2026-12-25_a41/submission_A42_all_temp_prob_plugin_cv10.csv` (`sha256: 3fd8a6a42b05…`) | `0.79953` / `0.79998` (`0.9112`) | preregistered Approach 42 primary; thr 0.408, 3.19% positive | READY (built) |
| 6 | `A41_all_plateau99` (Approach 41) | `artifacts/kaggle_candidates_2026-12-25_a41/submission_A41_all_plateau99_cv10.csv` (`sha256: b1944d46a499…`) | `0.76855` / `0.80383` (`0.9067`) | same scores, stricter threshold from 10 nights; best CV10 F1 (0.81857); thr 0.614, 2.62% positive | READY (built) |
| 7 | `A41_all_platt` (Approach 41) | `artifacts/kaggle_candidates_2026-12-25_a41/submission_A41_all_platt_cv10.csv` (`sha256: 4b4ef4cca96d…`) | `0.77809` / `0.80657` (`0.8981`) | temperature + bias calibration; thr 0.346, 2.83% positive | READY (built) |
| 8 | `A41_all_selfthr` (Approach 41) | `artifacts/kaggle_candidates_2026-12-25_a41/submission_A41_all_selfthr_cv10.csv` (`sha256: 98b8ef2e78f6…`) | `0.79998` / `0.80334` (`0.9067`) | threshold set from the test nights' own probabilities, no labels; thr 0.470, 2.98% positive | READY (built) |
| 9 | `C_exact_pr_infer_wake_mask` (Approach 35) | `artifacts/kaggle_candidates_2026-12-25/submission_4_C_exact_pr_infer_wake_mask.csv` (`sha256: dcdc4034b616…`) | `0.74159` / `0.79848` (`0.8838`) | Built & verified; tests exact-PR + Wake mask on baseline Candidate C (`thr=0.72252`, `2.53%` pos) | READY (built) |

## Queued to Build & Validate Next (Add Here When Locally Audited)

| Priority | Candidate Idea | Target Mechanism | Notes |
|---:|---|---|---|
| 1 | **Platt-scaled (temp + bias) + plug-in EF1** on `GRU_C + TCN_onset15 + TCN_onset5_15 + UNet_C` | Calibrates both slope and intercept per architecture before plug-in EF1 | Directly builds on `0.79292` winner |
| 2 | **Calibrated weighted ensemble + light 3 s smoothing + plug-in EF1** | Higher weight on `TCN_onset15` (`0.8919` standalone AP) + boundary smoothing | Targets `1,161` LONO overlap FP seconds |
| 3 | **Bottlenecked/regularized `1D U-Net` (`246 -> 64`, dropout `0.25–0.30`) on `enriched_onset15`** + temp/plug-in EF1 | Gives `1D U-Net` the onset-contrast signal without 246-ch overfitting | Upgrades 2nd of 3 architectures |
| 4 | **5-seed `BiGRU` on `enriched_onset15`** + temp/plug-in EF1 | Gives `BiGRU` the onset-contrast signal | Needs GPU (HubIA DGX / Colab A100) |
| 5 | **New sequence architectures ("more doctors")**: Conformer / Transformer / BiLSTM / ResNet1D + multi-scale onset windows (`3s, 5s, 10s, 15s, 30s`) | Breaks past 3-architecture ceiling toward `0.81–0.89` | Active in `beacon-opus-deep-research` |
