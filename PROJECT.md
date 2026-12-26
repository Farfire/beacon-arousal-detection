# Project

**Goal:** detect sleep arousals (short shifts towards wakefulness) for every second of a night, and **finish number one** in the [Beacon Biosignals Arousal Detection Challenge 2026](https://www.kaggle.com/competitions/beacon-biosignals-arousal-detection-challenge-2026) (F1 of the arousal class).

**Targets (Fabian, 2026-12-26):**
- **Rank 1, on the final ranking.** It uses 3 hidden nights; the public score uses 2 others. On 2026-12-26 we were 26th of 60 with 0.84543, and first place had 0.89843.
- **F1 of at least 0.90.** This is the number Kaggle ranks. Our best local mix had 0.841 on LONO.
- **AP (average precision) of at least 0.90.** Reached locally (LONO 0.927); never let it fall below, and keep raising it.
- **No overfitting:** a high public score that falls on the private nights is a failure. Rules in [RULES.md](RULES.md#protect-the-private-score).

**Data:** 15 nights, 12 channels at 250 Hz, expert sleep stages. 10 nights are labelled, 5 are the hidden test. The channel file names the cohort `dodo` (Dreem Open Dataset).

**In scope:** models, calibration, honest validation by whole nights, Kaggle uploads within the live quota.

**Never:** sharing the competition data, looking for the hidden test labels in the public Dreem dataset, using that dataset for training, tuning on Kaggle scores, paid compute.

Where things are: rules in [AGENTS.md](AGENTS.md) and [RULES.md](RULES.md), log in [HISTORY.md](HISTORY.md), lessons in [reports/FINDINGS.md](reports/FINDINGS.md), next work in [TODO.md](TODO.md), upload queue in [TO_TEST.md](TO_TEST.md).
