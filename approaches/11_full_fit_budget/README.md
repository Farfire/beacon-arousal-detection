# 11 · All fit-night seconds versus 60,000 sampled seconds (V2)

**Date:** 2026-11-15 · **Branch:** [`experiment/2026-11-15-full-fit`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-15-full-fit)
**Result:** pooled development F1 0.7433 (60k control) vs 0.7335 (all fit seconds) · **Kaggle public F1:** not submitted
**Status:** Dropped (more data did not help)

## What was tested
Does fitting on every second of the fit nights beat the 60,000-second sample?

## Method
Same multiscale HGB with all fit-night seconds: 0.7335 against the rerun 60k control 0.7433.

## Validation protocol
Separate protocol `cv_fullfit_v2`; only the control is comparable to V1.

## Score and decision
F1 here is pooled over all validated seconds (never an average of fold scores). It is a development score on reused nights, not a hidden-test estimate. Status above is the decision recorded in the project registry.


## Scripts and results
- [branch experiment/2026-11-15-full-fit](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-15-full-fit)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
