# 04 · Anomaly detection: autoencoder and DBSCAN

**Date:** 2026-11-14 · **Branch:** [`experiment/2026-11-14-anomaly-refinement`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-14-anomaly-refinement)
**Result:** pooled development F1 0.2310 (best: DBSCAN, context PCA8, q70) · **Kaggle public F1:** not submitted
**Status:** Dropped (negative result)

## What was tested
Treat arousals as anomalies relative to normal seconds.

## Method
Autoencoder (bottleneck 3 and 8, context variants, longer 150/300-iteration training) and DBSCAN clustering on PCA components, trained on non-arousal labels, so they are semi-supervised. Round one on main: autoencoder_context8 0.1587, autoencoder_8 0.1384, dbscan_pca8 0.1184. Refinement branch: DBSCAN with context PCA8 reached 0.2310; longer autoencoders reached 0.1537 to 0.1572.

## Validation protocol
`configs/cv.json` (V1): 3 folds split by whole night, 60,000 uniformly sampled fit seconds per fold, one calibration night per fold for the cutoff, all 10 labelled nights validated exactly once (281,520 seconds), seed 42+fold, 2 CPU threads.

## Score and decision
F1 here is pooled over all validated seconds (never an average of fold scores). It is a development score on reused nights, not a hidden-test estimate. Status above is the decision recorded in the project registry.


## Scripts and results
- [experiments/anomaly.py](../../experiments/anomaly.py)
- [refinement branch](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-14-anomaly-refinement)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
