# Kaggle Submission Waiting List (`TO_TEST.md`)

Prioritized queue of promising, locally validated candidates ready to submit on Kaggle as soon as daily quota resets (**up to 5 submissions per Kaggle day**, per Fabian's 2026-12-25 authorization).

## How agents use this file

1. **At the start of any Beacon session or scheduled run**, check live Kaggle quota in Chrome (`Default` profile, Bookmark Bar -> `Kaggle`, via focus-safe AppleScript/JS per `computer-control` skill).
2. **When quota is available (> 0 remaining)** and candidates below are marked **READY** (with verified 145,260-row CSV, exact `sample.csv` order, finite 0/1, SHA-256), submit the highest-priority candidates without hesitating (up to remaining quota, max 5/day).
3. **Who qualifies for this queue:** Any distinct, locally audited model/calibration/architecture candidate within **~5% of our best local V1 or LONO F1** (or setting a new AP / per-night / short-event record) that has a real reason to generalize well on hidden test nights.
4. **Right after Kaggle finishes scoring each upload:** remove it from `Ready to Submit`, append the verified entry to `logs/submissions.jsonl`, update `KAGGLE_LEADERBOARD.md`, and push to `main`.

## Ready to Submit (Next Quota Window — Resets ~2026-12-26 01:10 CET)

| Priority | Candidate | CSV Path (local, git-ignored) | Local V1 / LONO F1 (AP) | Why test on Kaggle | Status |
|---:|---|---|---:|---|---|
| 1 | `C_exact_pr_infer_wake_mask` (Approach 35) | `artifacts/kaggle_candidates_2026-12-25/submission_4_C_exact_pr_infer_wake_mask.csv` (`sha256: dcdc4034b616…`) | `0.74159` / `0.79848` (`0.8838`) | Built & verified; tests exact-PR + Wake mask on baseline Candidate C (`thr=0.72252`, `2.53%` pos) | READY (built) |

## Queued to Build & Validate Next (Add Here When Locally Audited)

| Priority | Candidate Idea | Target Mechanism | Notes |
|---:|---|---|---|
| 1 | **Platt-scaled (temp + bias) + plug-in EF1** on `GRU_C + TCN_onset15 + TCN_onset5_15 + UNet_C` | Calibrates both slope and intercept per architecture before plug-in EF1 | Directly builds on `0.79292` winner |
| 2 | **Calibrated weighted ensemble + light 3 s smoothing + plug-in EF1** | Higher weight on `TCN_onset15` (`0.8919` standalone AP) + boundary smoothing | Targets `1,161` LONO overlap FP seconds |
| 3 | **Bottlenecked/regularized `1D U-Net` (`246 -> 64`, dropout `0.25–0.30`) on `enriched_onset15`** + temp/plug-in EF1 | Gives `1D U-Net` the onset-contrast signal without 246-ch overfitting | Upgrades 2nd of 3 architectures |
| 4 | **5-seed `BiGRU` on `enriched_onset15`** + temp/plug-in EF1 | Gives `BiGRU` the onset-contrast signal | Needs GPU (HubIA DGX / Colab A100) |
| 5 | **New sequence architectures ("more doctors")**: Conformer / Transformer / BiLSTM / ResNet1D + multi-scale onset windows (`3s, 5s, 10s, 15s, 30s`) | Breaks past 3-architecture ceiling toward `0.81–0.89` | Active in `beacon-opus-deep-research` |
