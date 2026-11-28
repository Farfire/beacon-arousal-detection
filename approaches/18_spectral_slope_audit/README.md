# 18 · 30-45 Hz spectral slope compatibility audit

**Date:** 2026-11-23 · **Branch:** [`experiment/2026-11-23-spectral-slope`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-23-spectral-slope)
**Result:** pooled development F1 n/a (audit, no model fitted) · **Kaggle public F1:** not submitted
**Status:** Dropped (feasibility gate failed)

## What was tested
Check whether the recordings carry usable power at 30-45 Hz before building slope features.

## Method
Label-free audit of 32 non-overlapping 30 s blocks per night across 12 channels. The gate failed for all 2,560 sampled EEG block/channel pairs: median 35-45 / 25-30 Hz power ratio about 0.0004, so the signal is strongly attenuated there. No classifier was fitted.

## Validation protocol
No labels, stages or test signals read.

## Score and decision
F1 here is pooled over all validated seconds (never an average of fold scores). It is a development score on reused nights, not a hidden-test estimate. Status above is the decision recorded in the project registry.


## Scripts and results
- [branch experiment/2026-11-23-spectral-slope](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-23-spectral-slope)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
