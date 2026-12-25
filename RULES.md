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

- User authorizes submissions to this competition as part of daily research. Access Kaggle via Google Chrome's `Default` profile (Bookmark Bar -> `Kaggle`, `https://www.kaggle.com/competitions/beacon-biosignals-arousal-detection-challenge-2026`) using focus-safe AppleScript/JavaScript without raising Chrome (click Login -> Sign in with Google -> `arfire.fabian@gmail.com` if signed out, per `computer-control`). Read the live remaining quota and reset notice first. The limit is the live quota (5 per day when checked on 2026-12-25, manual uploads included); aim to use all of it every day. Local midnight may differ from reset.
- **Testing & queue policy:** Submit often. Any distinct candidate with a checked CSV and an idea worth testing goes in `TO_TEST.md` and is submitted when quota is available, even if its local score is below our best; closeness to our best local results (~5%) sets priority, not eligibility. Never tune thresholds blindly on leaderboard feedback. The public score uses about 36% of the test data and the final ranking the other 64%, from 2 selected submissions: choose those 2 on local and public evidence together, not on the best public score alone.
- Verify CSV columns identifier,target, all145260 expected unique IDs in sample order, finite0/1 targets, file hash and provenance. Do not upload raw data or labels.
- Log local result and live public score separately in `logs/submissions.jsonl` AND update `KAGGLE_LEADERBOARD.md` (mirroring all of Fabian's submitted solutions) immediately after Kaggle finishes scoring. Verify Complete/Success before claiming publication. Do not overwrite historical submissions.
- If login, CAPTCHA, quota, computer availability or competition closure prevents upload, retain the checked artifact and report the exact blocker. Do not bypass confirmations or silently switch accounts.

## Daily execution

- The active Orca automation runs locally at 01:00 Europe/Paris. Its precheck uses `schedlock gate beacon` with a 04:10 lease and a once-per-day guard. Start no new training or evaluation after 03:40. Check for another active campaign before training or submitting.
- For a dispatch failure, check Orca run history and `schedlock status` before considering recovery. Orca's manual **Run now** skips the scheduled precheck. Leave the day markers in place and resume at the next guarded occurrence once agent usage is available.
- Inspect latest index, champion, failures and backlog first. Research, prerecord a bounded candidate plan, then implement3–5 useful candidates if resources permit.
- Prioritize repeatable gains: preprocessing, normalization, spectral/wavelet changes, past/future context, sleep-stage interactions, temporal neural models, convergence, ensembles and eligible pretrained encoders.
- Push experiment branches and main metadata, update progress/backlog, and report meaningful changes and blockers concisely. Do not claim0.81+ until measured. Do not modify the CV automatically.
