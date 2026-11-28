# 01 · First baseline: Random Forest on 72 signal statistics

**Date:** 2026-11-14 · **Branch:** `main`
**Result:** pooled development F1 n/a (validated on nights 8-9 only) · **Kaggle public F1:** 0.16500
**Status:** Dropped (superseded)

## What was tested
First trainable submission, to have a score on the board.

## Method
Six statistics per second on each of the 12 channels (standard deviation, minimum, maximum, range, strongest frequency, power-weighted mean frequency) give 72 inputs. A 100-tree Random Forest with extra weight on the rare arousal class. No sleep stages, no neighbouring seconds.

## Validation protocol
Train on nights 0-7, validate on nights 8-9; probability cutoff chosen on validation F1 (so slightly optimistic). This is not the V1 protocol, so its score is not directly comparable with the rows below.

## Score and decision
F1 here is pooled over all validated seconds (never an average of fold scores). It is a development score on reused nights, not a hidden-test estimate. Status above is the decision recorded in the project registry.


## Scripts and results
- [baseline/train_baseline.py](../../baseline/train_baseline.py)
- [baseline/README_first_submission.md](../../baseline/README_first_submission.md)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
