# 19 · Acquisition lineage and named-channel audit

**Date:** 2026-11-24 · **Branch:** [`experiment/2026-11-24-acquisition-provenance`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-24-acquisition-provenance)
**Result:** pooled development F1 n/a (audit, no model fitted) · **Kaggle public F1:** not submitted
**Status:** Done (information only)

## What was tested
Establish where the data came from and whether channel order matches the public source.

## Method
All 15 NumPy headers match the 12-channel, float32, 250 Hz metadata. All 12 channel names match the source configuration but 6 positions differ; the mapping is recorded, not applied to any model. The exact acquisition filter response stays unknown.

## Validation protocol
Headers only; no waveform payload, labels or stages read.

## Score and decision
F1 here is pooled over all validated seconds (never an average of fold scores). It is a development score on reused nights, not a hidden-test estimate. Status above is the decision recorded in the project registry.


## Scripts and results
- [branch experiment/2026-11-24-acquisition-provenance](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-24-acquisition-provenance)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
