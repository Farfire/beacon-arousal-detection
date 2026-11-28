# 17 · Mastoid-referenced derivation pooling

**Date:** 2026-11-22 · **Branch:** [`experiment/2026-11-22-mastoid-pooling`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-22-mastoid-pooling)
**Result:** pooled development F1 0.7502 (mastoid_blend) · **Kaggle public F1:** not submitted
**Status:** Dropped (gain too small)

## What was tested
Pool only the five mastoid-referenced EEG derivations, since mixing references may make summaries inconsistent.

## Method
Best fixed blend 0.7502, +0.0029 over the local champion: all three folds gained and 8 of 10 nights improved, but the gain stayed below earlier unpromoted leads.

## Validation protocol
`configs/cv.json` (V1): 3 folds split by whole night, 60,000 uniformly sampled fit seconds per fold, one calibration night per fold for the cutoff, all 10 labelled nights validated exactly once (281,520 seconds), seed 42+fold, 2 CPU threads.

## Score and decision
F1 here is pooled over all validated seconds (never an average of fold scores). It is a development score on reused nights, not a hidden-test estimate. Status above is the decision recorded in the project registry.


## Scripts and results
- [experiments/mastoid_pooling.py on branch](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-22-mastoid-pooling/experiments/mastoid_pooling.py)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
