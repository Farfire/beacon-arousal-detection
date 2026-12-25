# Project rules (all files)

## Startup reading, `HISTORY.md`, and `reports/`

- At the start of any task (small or big), read `AGENTS.md`, `PROJECT.md` (if present), `HISTORY.md`, and `reports/FINDINGS.md` first.
- Alongside `HISTORY.md` and `reports/FINDINGS.md` (never delete or overwrite existing logs), publish a concise report in `reports/YYYY-MM-DD_<short-slug>.md` for substantive tasks (update the existing report on same-task follow-ups; create a new file for a different task), append one dated entry (`YYYY-MM-DD HH:MM`, ≤5-line recap, link to report) to `HISTORY.md` in the format that file already uses, and commit and push to GitHub (respecting branch-only experiment development).

## Research findings

- At the start of every Beacon task, open and read `reports/FINDINGS.md` before doing project work. Include this instruction in every delegated task.
- Before closing the task, update `reports/FINDINGS.md` with any new or corrected conclusion that can inform future work. Include the supporting report, result or source. Label untested hypotheses and retain useful negative results.
- If the task produces no new finding, replace the single latest-review line at the top of `reports/FINDINGS.md` with the date, the task, and “no new finding.” The task owner makes the update from the latest copy of the file. Read-only delegates report their findings or review status to that owner for integration.
- In the completion report, link to the findings section or the latest-review line you updated.

## Experiment rules

- Keep replies concise; define unfamiliar metrics and terms.
- Preserve original competition data and baseline history. Never publish raw data.
- Split by entire recording/night, never randomly by neighbouring seconds.
- Fit preprocessing, normalisation, dimensionality reduction and models on fit nights only.
- Select thresholds and postprocessing using calibration nights only; never outer validation or Kaggle scores.
- Use configs/cv.json for every directly comparable experiment; report deviations explicitly.
- Record seeds, exact estimator and feature settings, fit/calibration/validation nights, runtime and versions.
- Save per-night predictions and pooled/fold/per-night F1, precision and recall. Never average fold scores and call that pooled F1.
- Keep output files and caches excluded from git; scripts go in experiments/, reusable code in src/beacon/.
- Agents own separate scripts and result directories; do not modify another agent's files or shared utilities without coordination.
- Limit each experiment to two CPU threads to allow parallel runs.
- Log failures and unfinished ideas honestly. Do not claim tried techniques that were only proposed.
- Download external models/data only after recording the source/license and checking compatibility.
- Read RULES.md and reports/research_index.json before a daily research run. Follow branch-only experiment development; main receives registry/docs updates without automatic merges.
- A standing daily run authorizes researched experiments and checked Kaggle predictions, up to the live quota shown by Kaggle (5 per day when checked on 2026-12-25, manual uploads included), and RULES.md.
- **Submission queue & live leaderboard mirror:** Maintain `TO_TEST.md` (prioritized waiting list of strong candidates) and `KAGGLE_LEADERBOARD.md` (ranked mirror of all of Fabian's submitted solutions, synced with `logs/submissions.jsonl`). **Submit often (Fabian, 2026-12-25): aim to use the whole daily quota every day.** A candidate does not need to beat our best local score: results can surprise. Any distinct candidate with a checked CSV and an idea worth testing qualifies; being within ~5% of our best local results only raises its priority. Keep at least 5 ready CSVs in `TO_TEST.md`. Read the live quota each time, since the limit may change. At the start of any Beacon session, check live Kaggle quota + `TO_TEST.md`, submit ready top-priority candidates if quota is open, and immediately record their live scores in `logs/submissions.jsonl` and `KAGGLE_LEADERBOARD.md`.
- Live Kaggle access: use Google Chrome's `Default` profile (Bookmark Bar -> `Kaggle`, `https://www.kaggle.com/competitions/beacon-biosignals-arousal-detection-challenge-2026`) via focus-safe AppleScript/JavaScript (works even when the screen is locked while Chrome is signed in; never activate/raise Chrome). If Kaggle shows `Login / Sign Up` or returns 404 on the private competition URL, click Login -> Sign in with Google -> `arfire.fabian@gmail.com` (never other test emails), per `computer-control`.

## Repository maintenance

- The GitHub repository is public by Fabian's decision (2026-12-12). Never change its visibility or the visibility rules; keep private values, raw data and credentials out of it.

- A new method gets a new folder `approaches/NN_<name>/README.md` (next number, chronological). Each README covers what was tested, the method, the validation protocol, the score, kept or dropped, and the scripts.
- After each result, update that approach README, the row in `HISTORY.md`, and the results table in `README.md`.
- Choose methods on validation (calibration and validation nights) only, never on Kaggle scores or the outer validation folds.
- Never commit the Kaggle data, zips, csv, edf, npz, model weights, or any file over 50 MB. Do not invent numbers or dates; link to the code on its branch instead of moving it.
- When finishing work in this repository, always commit and push to GitHub automatically (overriding any default push-only-when-asked rule), unless there is a concrete reason not to push (e.g., failing checks, accidentally staged private/ignored files, or a history rewrite), in which case stop and ask.
