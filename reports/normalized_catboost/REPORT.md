# Normalized CatBoost and fixed equal-weight HGB ensemble

Exploratory development comparison on frozen configs/cv.json; whole-night fit/calibration/validation split, seeds 42/43/44, uniformly sampled 60,000 fitting seconds per fold, all 281,520 validation seconds across ten nights exactly once. Thresholds selected only from each fixed calibration night using the shared 201-quantile grid and >= convention. No refitting after calibration.

Features are the unchanged 502-column multiscale combined representation. Independently for each night, label-free whole-night median/IQR normalization is used alongside raw measurements and expert stage indicators; temporal context uses previous and future 5/15/30/60-second signal summaries. This is offline inference with future samples and full-night unlabeled adaptation, never validation labels.

## Fixed candidates

1. CatBoost 1.2.10: 600 iterations, depth 6, learning rate .06, Logloss, automatic Balanced class weights, L2 leaf penalty 3, two CPU threads, no early stopping. Five-second probability mean.
2. Same settings at depth 8.
3. Parent-authorized, preregistered equal-weight blend of unsmoothed depth-6 CatBoost and unchanged multiscale HGB (200 iterations, 31 leaves), followed by exactly one five-second mean. Both fit identical samples. No weight search or outer-label cutoff selection.

Full settings, versions, exact fold/night metrics, cutoffs, source hashes and runtimes are in each aggregate JSON. Local prediction CSV files are intentionally untracked. Audit hashes are in audit.json. Training logs are in logs/normalized_catboost*.log.

## Results

- Depth 6 pooled F1: 0.741658024767; precision 0.715681657641; recall 0.769591087479. Fold F1: 0.753547423450 / 0.675931401538 / 0.767128792445. Slightly below the existing 0.743295 champion.
- Depth 8 pooled F1: 0.727366520506; precision 0.741227493757; recall 0.714014432207. Fold F1: 0.722183344997 / 0.672824791418 / 0.771320151787. Below the champion.
- Equal-weight ensemble pooled F1: 0.747287678806; precision 0.822732805843; recall 0.684517027472. Fold F1: 0.724629336404 / 0.758702531646 / 0.773018414732. Improvement of approximately 0.003993 over the existing champion; all three folds improve. Fixed calibration cutoffs: 0.613756677775 / 0.577440709984 / 0.563442585657. Total evaluation runtime 180.27 seconds.

F1 combines precision (the share of positive predictions that are correct) and recall (the share of true events detected). These are exploratory development scores, not untouched test estimates and not Kaggle leaderboard scores.

No standalone CatBoost candidate was selected for final training. The unchanged equal-weight ensemble was selected for final fit on nights 0–8 (same uniform 60,000-second sample, seed 42), followed by calibration on night 9 without refitting. The shared evaluator and frozen protocol were not modified. No Kaggle uploads were performed.

## Primary source

[CatBoost training parameters](https://catboost.ai/docs/en/references/training-parameters/common), accessed 2026-11-15: fixed iterations/depth/rate and automatic Balanced weighting motivated this bounded comparison.

## Final artifact

The fixed equal-weight ensemble trained and generated all 145,260 test identifiers in sample order. Its persisted model was reloaded and reproduced every test prediction exactly. Final-fit provenance, model settings, cutoff and hashes are in final_fit_manifest.json. CSV/model files stay in local artifacts/normalized_catboost/equalweight/. No upload occurred.
