# 24 · External PhysioNet pilot with Beacon-trained trees

**Date:** 2026-11-26 · **Branch:** [`experiment/2026-11-26-extended-research`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-26-extended-research) (archived on GitHub)
**Result:** pooled development F1 0.0335 external pooled F1 (best of six variants) · **Kaggle public F1:** not submitted
**Status:** Dropped (negative result)

## What was tested
Does a compact Beacon-trained tree model transfer to other public recordings?

## Method
Six compact two- or three-channel tree variants applied to 12 PhysioNet nights with Beacon-fitted thresholds. Best external F1 0.03354. Channels and annotation mix differ (the selected positives were respiratory-effort-related arousals), so this is evidence against direct transfer of that setup and says nothing about the 12-channel model or external pretraining. Recorded in [FINDINGS.md](../../reports/FINDINGS.md).

## Validation protocol
External nights, Beacon-fitted thresholds. Not V1.

## Score and decision
F1 here is pooled over all validated seconds (never an average of fold scores). It is a development score on reused nights, not a hidden-test estimate. Status above is the decision recorded in the project registry.


## Scripts and results
- [External pilot protocol](https://github.com/Farfire/beacon-arousal-detection/blob/5e68fac030ff7eec6a6131b097bc0b985d3839e9/reports/extended_research/EXTERNAL_DATA.md)
- [Archive results and limitations](https://github.com/Farfire/beacon-arousal-detection/blob/5e68fac030ff7eec6a6131b097bc0b985d3839e9/reports/extended_research/RESULTS.md)
- [External pilot code](https://github.com/Farfire/beacon-arousal-detection/blob/5e68fac030ff7eec6a6131b097bc0b985d3839e9/experiments/extended_external.py)
- [reports/FINDINGS.md](../../reports/FINDINGS.md)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
