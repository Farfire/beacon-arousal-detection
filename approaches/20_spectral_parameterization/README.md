# 20 · Peak and background spectral separation (FOOOF) feasibility

**Date:** 2026-11-25 · **Branch:** [`experiment/2026-11-25-spectral-parameterization`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-25-spectral-parameterization)
**Result:** pooled development F1 n/a (feasibility audit, no model fitted) · **Kaggle public F1:** not submitted
**Status:** Dropped (feasibility gates failed)

## What was tested
Check whether FOOOF-style aperiodic background fits are stable on these recordings.

## Method
2,560 spectra, 7,680 attempted fits. Primary fit quality 31.2% against 95% required; exponent stability 34.7% against 90% required. Both gates failed, so no classifier was built.

## Validation protocol
Label-free, FOOOF 1.1.1, 2 CPU threads.

## Score and decision
F1 here is pooled over all validated seconds (never an average of fold scores). It is a development score on reused nights, not a hidden-test estimate. Status above is the decision recorded in the project registry.


## Scripts and results
- [branch experiment/2026-11-25-spectral-parameterization](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-25-spectral-parameterization)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
