# Daily research and publishing rules

Applies to all experiments and scheduled research. AGENTS.md remains the concise entry point.

## GitHub workflow

- Repository: public Farfire/beacon-arousal-detection. Fabian decided it stays public: never change its visibility or this rule. Never commit private values, credentials, raw data, or personal operational details.
- main holds the stable reference implementation, shared evaluation, documentation and global research registry.
- New substantial ideas use experiment/YYYY-MM-DD-short-name branches and isolated worktrees. Multiple parameter runs belong in one idea branch, not one branch per setting.
- Worktrees are active leases, not sleeping storage. All scheduled and interactive agents must follow the shared archive-and-remove lifecycle in `~/.agents/AGENTS.md`; retain pushed branches and preserve needed ignored outputs in the repository common Git directory before removing a completed worktree.
- Commit and push executable code, exact configs, aggregate metrics, sources and notes on each idea branch. Do not merge branches automatically.
- After each completed idea, add a compact result to reports/research_index.json on main: branch, commit, script, settings/result paths, protocol hash, fold/pooled results, outcome and next step. Commit this index update directly on main.
- Never commit raw signals, labels, feature caches, full prediction files, models, credentials, symlinks into local datasets, or environment folders. Use explicit file staging and inspect the staged list before every push.
- When finishing work in this repository, always commit and push to GitHub automatically unless there is a concrete reason not to push (e.g., failing tests, sensitive/ignored files in the diff, or a history rewrite), in which case stop and ask.

## Evaluation

- Freeze configs/cv.json for this comparison series. It fixes whole-night fit/calibration/validation sets, seeds and uniform60k fitting sample. Use every validation second.
- No labels from calibration or validation may enter feature fitting or classifier training. Choose cutoffs only on calibration nights. Never refit after calibration and pretend the cutoff has been validated for that changed model.
- Use the shared201-quantile cutoff grid and >= decision convention. Independent feature construction within each night may use future signal samples for offline predictions, but must explicitly state that latency and whether full-night label-free normalization is used.
- A different data fraction, evaluation split, sample scheme or metric defines a new protocol. Version it, rerun reference and champion, and keep it separate from historical comparisons.
- Report pooled F1 and every fold/night, precision, recall, calibration cutoffs, fit rows, exact preprocessing, model settings/default versions, seed, runtime, source hash and warnings. Save predictions locally for audit.
- Model selection already reused these nights; call scores exploratory development scores. Never describe them as untouched test performance or compare them directly with Kaggle F1.
- Inspect convergence warnings. Count a failed install or failed fit as failed, not as a tested successful technique.

## Research and data

- Read primary papers, author repositories, official model cards and package docs; record exact links, access date and which tested idea they motivated.
- Before pretrained weights or external data, check license, required channels/derivations, sampling rate, output resolution and overlap with competition nights. Do not treat unavailable channels as interchangeable. Log incompatibility; do not force an invalid comparison.
- Verify loader against recordings.csv, channels.csv, targets_train.csv, sample.csv and supplied original walkthrough. Preserve all15 nights,12channels,250Hz, one target per second; identifier=record*100000+second.
- Treat the supplied expert hypnogram as allowed input. Check labels before imposing wake masking; coarse sleep-stage epochs may overlap arousal seconds.
- No paid compute, credential changes, dataset publication or contact with other teams without further authorization.

## Kaggle submissions

- User authorizes submissions to this competition as part of daily research. Access Kaggle with the `kaggle` command line (see "Kaggle access" in [AGENTS.md](AGENTS.md)). Read the live remaining quota and reset notice first. The limit is the live quota (5 per day when checked on 2026-12-25, manual uploads included); aim to use all of it every day. Local midnight may differ from reset.
- **Testing & queue policy:** Submit often. Any distinct candidate with a checked CSV and an idea worth testing goes in `TO_TEST.md` and is submitted when quota is available, even if its local score is below our best; closeness to our best local results (~5%) sets priority, not eligibility. Never tune thresholds blindly on leaderboard feedback. The final ranking uses other nights than the public score: see [Protect the private score](#protect-the-private-score).
- Verify CSV columns identifier,target, all145260 expected unique IDs in sample order, finite0/1 targets, file hash and provenance. Do not upload raw data or labels.
- Log local result and live public score separately in `logs/submissions.jsonl` AND update `KAGGLE_LEADERBOARD.md` (mirroring all of Fabian's submitted solutions) immediately after Kaggle finishes scoring. Verify Complete/Success before claiming publication. Do not overwrite historical submissions.
- If login, CAPTCHA, quota, computer availability or competition closure prevents upload, retain the checked artifact and report the exact blocker. Do not bypass confirmations or silently switch accounts.

## Protect the private score

- Kaggle's evaluation page: the public score is **2 nights**, the final ranking is **3 other nights**. Simulated on our 10 labelled nights (2,520 such splits of the best mix), the private score is 0.085 below the public one or worse in 5% of splits, and 0.10 above or better in 5%, by luck alone. So a public score says little about one model, and a jump or drop of a few points is not a reason to change course.
- **Choose with local scores only** (LONO first, V1 as a second opinion), and only gains that are spread over nights: at least 6 of 10 LONO nights better, worst night no lower than -0.02, still there with exact thresholds. A clear local gain (Approach 45, 10 of 10 nights) won on both simulated halves in every split; two mixes with the same local score swapped places in about half of them.
- Uploads answer a question (does this kind of model transfer?). They never pick a threshold, a weight or a seed.
- **Alarm:** a public score more than 0.10 away from the LONO score of the same recipe means a possible bug or leak. Check the file and the folds before anything else.
- **Final two submissions:** the best local mix, and a second one that is built differently and has the best worst night locally. Fabian confirms them before the competition closes.
- The 10 local nights are reused by every test, so local scores drift upwards too. Write the plan and its success rule first, count how many variants were compared, and prefer changes with a reason behind them.
- Rerun the simulation when the best mix changes: [public_private_sim.py](https://github.com/Farfire/beacon-arousal-detection/blob/experiment/2026-12-26-osf-pretrained/experiments/public_private_sim.py).

## Daily execution

- **Three agents a night, all on Claude Opus 5.6, helpers included** (Fabian, 2026-12-26): the strategist at 23:30 reviews the whole history and writes the night's goal; the night researcher at 01:00 does the work; the verifier at 08:00 checks from the files whether the goal was reached. They hand over through one file per night: [reports/nights](reports/nights/README.md).
- Each one runs as an Orca automation behind `schedlock` (one scheduled task at a time, once per day). Their prompts only point to these files, so rules and numbers live here.
- **Order of the 01:00 run:** (1) read the night's goal; (2) collect, audit and record finished jobs; (3) work on the targets, on HubIA (`hubia-dgx`) or Colab (`google-colab`); (4) after the Kaggle reset, upload the best `TO_TEST.md` candidates and record their scores; (5) fill the "Work" section, log with `history-md`, push, release the lock.
- **Use the GPUs generously** (Fabian, 2026-12-26): keep 4 HubIA jobs (the account's limit) running or queued at all times, with enough work to last until the next night. For this project a job may stay queued longer than the 5 minutes of the `hubia-dgx` skill. Sweeps of settings are welcome when they are chosen on calibration nights.
- **GPU jobs may keep running after the run ends.** Leave their job numbers and the exact next step in `HISTORY.md` (`In progress`) and `TODO.md`. Start no new local work after 03:40.
- **What counts as progress:** a new kind of model, new training data or a new training signal, measured on V1 and LONO against the current best mix. Re-scoring saved predictions alone is not a night's work.
- **Honest results:** a plan before scores, no choice on validation nights or Kaggle, failures logged. After two runs without a gain, close the bet.
- For a dispatch failure, check Orca run history and `schedlock status` before considering recovery. Orca's manual **Run now** skips the scheduled precheck. Leave the day markers in place and resume at the next guarded occurrence.
- Check for another active campaign before training or submitting. Do not modify the CV automatically.
