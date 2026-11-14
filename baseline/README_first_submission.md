# Beacon Arousal Detection

Competition: https://www.kaggle.com/competitions/beacon-biosignals-arousal-detection-challenge-2026

Detect brief shifts towards wakefulness in sleep recordings, one label per second.

## Project files

- `beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data/`: original 32 competition files, preserved unchanged. All files verified against the downloaded ZIP's CRC checksums (checks for accidental corruption); see `baseline/data_verification.json`.
- `inspect_data.ipynb`: existing exploration notebook, preserved.
- `baseline/train_baseline.py`: first trainable algorithm.
- `baseline/requirements.txt`: exact installed package versions.
- `baseline/run.log`: execution log.
- `baseline/artifacts/`: cached measurements, model, validation predictions, summary, and submission.

## Simple first algorithm

For each second, compute six measurements on each of the 12 channels: standard deviation (signal variability), minimum, maximum, range, strongest frequency, and average frequency weighted by signal power. This gives 72 inputs per second.

A Random Forest combines the votes of 100 decision trees. The model gives more weight to the rare arousal class. It is intentionally a basic starting point and does not use sleep stages or surrounding seconds.

Train on nights 0–7 and validate on nights 8–9. Keeping whole nights separate prevents neighbouring seconds from the same night appearing on both sides. Choose a probability cutoff using validation F1 (a score balancing false alarms and missed arousals). Because the cutoff is chosen on these nights, this is a development score rather than an independent final estimate.

Refit on all ten labelled nights and predict the five test nights. Before saving, verify that every sample identifier appears exactly once, in the sample order, with a target of 0 or 1.

## Reproduce

From this project directory:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r baseline/requirements.txt
.venv/bin/python -u baseline/train_baseline.py
```

Upload `baseline/artifacts/submission_fabian_rf.csv` using Kaggle's **Submit Prediction → File Upload**. The file must contain `identifier,target` and exactly 145,260 prediction rows.

## Rules

Keep the data within the competition. The host also advises limiting agent use to maximize learning. This project provides only an initial baseline; inspect the code and develop subsequent experiments yourself.

The original ZIP remains in Downloads; nothing needed restoring from Trash.

## First Kaggle submission — 14 November 2026

Accepted and scored successfully. Team name: **Fabian**. Public F1: **0.16500**. Rank at submission: **8 of 8 ranked teams**. This is an initial working baseline, with substantial room for improvement.
