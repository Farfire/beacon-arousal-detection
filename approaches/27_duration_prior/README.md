# 27 · Sampled-label duration prior (preregistered, not run)

**Date:** 2026-11-28 · **Branch:** [`experiment/2026-11-28-duration-prior`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-28-duration-prior)
**Result:** original plan not run; tested on the Approach 45 mix on 2026-12-26, no gain (LONO F1 0.727 to 0.827 against 0.8374) · **Kaggle public F1:** not submitted
**Status:** Closed on 2026-12-26 ([review](../../reports/nights/EXPERIMENT_AUDIT.md))

**2026-12-04 scheduled preflight:** Still not run. The available archived queue/U-Net decoder CSVs contain binary decisions, while this plan requires the frozen DINO/temporal continuous scores before hysteresis; the required score banks were not found in the active checkout or retained extended-research artifacts. No substitute was evaluated and no model was trained. Kaggle CLI is absent and unauthenticated leaderboard/submission endpoints returned HTTP 404, so current score, submission history, quota, and reset remain unverified. Resume only after recovering the exact score banks with provenance and authenticated live Kaggle access.

## What is planned
Test whether a smooth duration penalty suppresses implausible long alerts on the frozen DINO/temporal blend.

## Method
Preregistered: an upper-tail-only penalty is primary, two-sided secondary, learned from fit-night labels only, with no later tuning. Earlier hard duration filters were negative, so this is a bounded ablation. Only the plan exists.

## Validation protocol
`configs/cv.json` (V1): 3 folds split by whole night, 60,000 uniformly sampled fit seconds per fold, one calibration night per fold for the cutoff, all 10 labelled nights validated exactly once (281,520 seconds), seed 42+fold, 2 CPU threads.

## Score and decision
F1 here is pooled over all validated seconds (never an average of fold scores). It is a development score on reused nights, not a hidden-test estimate. Status above is the decision recorded in the project registry.


## Scripts and results
- [reports/FINDINGS.md](../../reports/FINDINGS.md)
- [November 30 artifact audit](../../logs/PROGRESS.md#2026-11-30--duration-prior-provenance-audit)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [HISTORY.md](../../HISTORY.md)
