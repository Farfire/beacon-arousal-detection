# 21 · Arousal morphology and spectral background analysis

**Date:** 2026-11-26 · **Branch:** [`experiment/2026-11-26-arousal-morphology`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-26-arousal-morphology)
**Result:** pooled development F1 0.7063 (past30_context_centered) · **Kaggle public F1:** not submitted
**Status:** Analysis; model not promoted

## What was tested
Study what the 868 labelled events look like and where the champion fails.

## Method
Events last 3 to 23 s (median 8 s). Short events (1-5 s) are 22% of events but 61% of completely missed events. Channel analysis found consistent 16-35 Hz changes in chin and central EEG. In a matched small classifier, subtracting a past-only spectral background raised F1 from 0.381 to 0.583; the best richer centred aggregation reached 0.7063.

## Validation protocol
`configs/cv.json` (V1): 3 folds split by whole night, 60,000 uniformly sampled fit seconds per fold, one calibration night per fold for the cutoff, all 10 labelled nights validated exactly once (281,520 seconds), seed 42+fold, 2 CPU threads.

## Score and decision
F1 here is pooled over all validated seconds (never an average of fold scores). It is a development score on reused nights, not a hidden-test estimate. Status above is the decision recorded in the project registry.


## Scripts and results
- [experiments/arousal_morphology_context.py on branch](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-26-arousal-morphology/experiments/arousal_morphology_context.py)
- [findings](../../reports/FINDINGS.md)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
