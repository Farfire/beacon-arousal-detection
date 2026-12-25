# Project

**Goal:** detect sleep arousals (short shifts towards wakefulness) for every second of a night, and rank as high as possible in the [Beacon Biosignals Arousal Detection Challenge 2026](https://www.kaggle.com/competitions/beacon-biosignals-arousal-detection-challenge-2026) (F1 of the arousal class).

**Data:** 15 nights, 12 channels at 250 Hz, expert sleep stages. 10 nights are labelled, 5 are the hidden test. The channel file names the cohort `dodo` (Dreem Open Dataset).

**In scope:** models, calibration, honest validation by whole nights, Kaggle uploads within the live quota.

**Never:** sharing the competition data, looking for the hidden test labels in the public Dreem dataset, using that dataset for training, tuning on Kaggle scores, paid compute.

Where things are: rules in [AGENTS.md](AGENTS.md) and [RULES.md](RULES.md), log in [HISTORY.md](HISTORY.md), lessons in [reports/FINDINGS.md](reports/FINDINGS.md), next work in [TODO.md](TODO.md), upload queue in [TO_TEST.md](TO_TEST.md).
