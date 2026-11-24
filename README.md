# Beacon Arousal Detection

Detect brief sleep arousals once per second in 12-channel overnight recordings.

## Current result

Last verified public Kaggle F1: **0.74500**, rank **11**, checked on **2026-11-23**, under team **FARFIRE**. The **2026-11-24** refresh was blocked by the locked Mac; these values are historical. The original score was0.16500; intermediate contextual model0.60577. F1 balances false alarms and missed arousal seconds.

The published model uses whole-night label-free robust normalization, amplitude/band-power inputs, sleep stages,5/15/30/60-second past/future context and fixed5-second probability smoothing. Its original-protocol exploratory pooled cross-validation F1 is0.743295. Source is kept on `experiment/2026-11-14-multiscale` rather than automatically merged.

`reports/research_index.json` is the authoritative current cross-branch index and champion pointer; `reports/research_comparison.csv` contains compact results. These reused-night development scores are separate from Kaggle's hidden test score. The private repository keeps experiment code on idea branches; main tracks shared evaluation, aggregate results and documentation.

Daily research is scheduled at midnight local Europe/Paris under automation `beacon-daily-research-and-submissions`. See `RULES.md` and `docs/DAILY_AUTOMATION_PROMPT.md`. Configuration does not establish that any particular scheduled run completed.

## Layout

- `AGENTS.md`: project-wide experiment and collaboration rules.
- `TODO.md`: completed work and remaining research ideas.
- `configs/cv.json`: fixed fit/calibration/validation nights and sampling settings.
- `src/beacon/`: reusable evaluation and metric utilities.
- `experiments/`: supervised, wavelet/context, anomaly, references, summarization and selected-model scripts.
- `tests/`: evaluation-integrity checks.
- `reports/`: complete configurations, results, comparisons, predictions and independent audit.
- `logs/`: progress, run logs and environment/source manifests.
- `artifacts/selected/`: trained model, fitting sample, calibration output and verified submission.
- `baseline/`: unchanged first-baseline source, cache and submission history.
- `beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data/`: original competition files, preserved unchanged.
- `inspect_data.ipynb`: pre-existing exploration notebook.

## Setup and reproduce

Use Python 3.10 or a compatible version with the pinned packages:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
PYTHONPATH=src .venv/bin/python experiments/references.py
.venv/bin/python experiments/supervised.py
PYTHONPATH=src .venv/bin/python experiments/wavelet_context.py
.venv/bin/python experiments/anomaly.py
.venv/bin/python experiments/train_selected.py
.venv/bin/python experiments/summarize.py
```

Run from this project root. On a clean copy, restore the competition data to the original data folder and first run `.venv/bin/python baseline/train_baseline.py` to rebuild the original 72-feature caches used by comparison experiments. The working project already has these caches. Source scripts limit learning tasks to two threads. Feature caches accelerate repeat runs; clear the appropriate branch cache if changing feature definitions. Do not mix feature versions or reuse models with a different feature ordering.

## Evaluation safeguards

Whole nights remain separate. Fit transformations use fit nights only; cutoffs use calibration nights only; outer validation uses full nights. Every labelled second is validated once. Selecting the best experiment from these folds makes these development results, not an unbiased final claim. Autoencoder and DBSCAN training uses normal labels and is therefore semi-supervised.

The selected artifact fits 60,000 uniformly sampled seconds from nights 0–8 and calibrates on night 9, without refitting. The submission matches the sample identifiers exactly, with 145,260 binary targets. Exact cutoff, software versions, feature settings, source hashes and fitting indices are saved in its manifest.

## Data and competition

Competition: https://www.kaggle.com/competitions/beacon-biosignals-arousal-detection-challenge-2026

All 32 original files were verified against the downloaded ZIP. Keep data private within the competition. The supplied walkthrough and host's learning guidance remain in the original data folder. No extra dataset or pretrained weights were downloaded in this campaign.
