# 26 · DINOv2 adapters on spectrograms (best local score)

**Date:** 2026-11-27 · **Branch:** [`experiment/2026-11-27-dino-adaptation`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-27-dino-adaptation)
**Result:** pooled development F1 0.7987 (strong_dino_robust_lora) · **Kaggle public F1:** not submitted
**Status:** Exploratory best; not promoted (reused development nights)

## What was tested
Add a vision-transformer branch on median-subtracted spectrograms to the frozen temporal + U-Net detector.

## Method
Six-epoch rank-4 LoRA on median-subtracted spectrograms reached 0.79870 against the matched temporal reference 0.79254; eight nights improved, the worst lost 0.022. The central 95% of paired resampling deltas was [0.0017, 0.0102]. A band-features-only head scored 0.7950 at low compute. A past-only streaming replay with trailing frozen DINO scored 0.5336, so real-time use needs work. Many variants were compared on the same reused nights.

## Validation protocol
`configs/cv.json` (V1): 3 folds split by whole night, 60,000 uniformly sampled fit seconds per fold, one calibration night per fold for the cutoff, all 10 labelled nights validated exactly once (281,520 seconds), seed 42+fold, 2 CPU threads. Fixed 0.35 weight on the added log odds; cutoffs from calibration nights.

## Score and decision
F1 here is pooled over all validated seconds (never an average of fold scores). It is a development score on reused nights, not a hidden-test estimate. Status above is the decision recorded in the project registry.

No competition fit or submission. Next: validate on new independent recordings, recover short missed events, learn onset and offset separately.

## Scripts and results
- [experiments/dino_compare.py on branch](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-11-27-dino-adaptation/experiments/dino_compare.py)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
