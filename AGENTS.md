# Project rules (all files)

## Startup reading, `HISTORY.md`, and `reports/`

- At the start of any task (small or big), read `AGENTS.md`, `PROJECT.md` (if present), `HISTORY.md`, and `reports/FINDINGS.md` first.
- Log every substantive task with the `history-md` skill (when to add or update a `HISTORY.md` entry or a report). In this project: also update the approach README, the tables in `README.md` and `HISTORY.md`, and `reports/FINDINGS.md`; commit and push the log on `main`, the code on its experiment branch.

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
- Read RULES.md, the latest file in reports/nights/ and reports/research_index.json before a daily research run. Follow branch-only experiment development; main receives registry/docs updates without automatic merges.
- A standing daily run authorizes researched experiments and checked Kaggle predictions, up to the live quota shown by Kaggle (5 per day when checked on 2026-12-25, manual uploads included), and RULES.md.
- **Submission queue & live leaderboard mirror:** Maintain `TO_TEST.md` (prioritized waiting list of strong candidates) and `KAGGLE_LEADERBOARD.md` (ranked mirror of all of Fabian's submitted solutions, synced with `logs/submissions.jsonl`). **Submit often (Fabian, 2026-12-25): aim to use the whole daily quota every day.** A candidate does not need to beat our best local score: results can surprise. Any distinct candidate with a checked CSV and an idea worth testing qualifies; being within ~5% of our best local results only raises its priority. Keep at least 5 ready CSVs in `TO_TEST.md`. Read the live quota each time, since the limit may change. At the start of any Beacon session, check live Kaggle quota + `TO_TEST.md`, submit ready top-priority candidates if quota is open, and immediately record their live scores in `logs/submissions.jsonl` and `KAGGLE_LEADERBOARD.md`.
- **Kaggle access:** use the official `kaggle` command line (already signed in on this Mac; its login file stays outside the repository). `kaggle competitions submission-limits beacon-biosignals-arousal-detection-challenge-2026 --json` shows uploads used today (`numToday`; the limit was 5 per day on 2026-12-25, reset at midnight UTC, 01:00 in Paris in winter). `kaggle competitions submit beacon-biosignals-arousal-detection-challenge-2026 -f FILE -m "NAME" --wait 300` uploads and waits for the score. `kaggle competitions submissions beacon-biosignals-arousal-detection-challenge-2026 --csv` lists the scores. "Authentication required" can be a stale login or the VPN: run it again with the VPN off, then refresh the login with `~/.local/share/uv/tools/kaggle/bin/python -c "from kagglesdk import KaggleClient; from kagglesdk.kaggle_creds import KaggleCredentials as K; K.load(client=KaggleClient()).refresh_access_token()"` (worked on 2026-12-26). Fallback only if the command fails: Chrome's `Default` profile without raising it, per `computer-control`, signing in only with `arfire.fabian@gmail.com`.

## Repository maintenance

- The GitHub repository is public by Fabian's decision (2026-12-12). Never change its visibility or the visibility rules; keep private values, raw data and credentials out of it.

- A new method gets a new folder `approaches/NN_<name>/README.md` (next number, chronological). Each README covers what was tested, the method, the validation protocol, the score, kept or dropped, and the scripts.
- After each result, update that approach README, the row in `HISTORY.md`, and the results table in `README.md`.
- Choose methods on validation (calibration and validation nights) only, never on Kaggle scores or the outer validation folds.
- Never commit the Kaggle data, zips, csv, edf, npz, model weights, or any file over 50 MB. Do not invent numbers or dates; link to the code on its branch instead of moving it.
- When finishing work in this repository, always commit and push to GitHub automatically (overriding any default push-only-when-asked rule), unless there is a concrete reason not to push (e.g., failing checks, accidentally staged private/ignored files, or a history rewrite), in which case stop and ask.
