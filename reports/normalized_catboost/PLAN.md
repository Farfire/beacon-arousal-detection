# Preregistered bounded normalized CatBoost comparison

- Date: 2026-11-15. Branch: experiment/2026-11-15-normalized-catboost.
- Fixed candidate order: 600 trees/depth 6/learning rate .06, then 600 trees/depth 8/learning rate .06.
- Both use CatBoost Logloss, Balanced automatic class weights, L2 leaf penalty 3, CPU/two threads, seeds 42/43/44, no validation-dependent stopping, and fixed five-second probability averaging.
- All 502 existing multiscale combined features: raw and independently label-free whole-night robust normalized measurements; stage indicators; exclusive past/future 5/15/30/60-second contexts. This is offline inference using future signal samples and full-night unlabeled statistics.
- Shared evaluator and frozen configs/cv.json, uniform 60,000 fit seconds per fold, full calibration and validation nights; calibration-only 201-quantile cutoff grid and >= decisions. Full validation coverage exactly once across 10 nights.
- Comparator: existing multiscale combined_smooth5 pooled exploratory F1 .743295.
- If meaningfully better, final fit uses nights 0–8 with the same uniform 60,000 sample/seed 42, calibrates night 9, does not refit, predicts test nights 10–14 and checks all 145,260 identifiers. No Kaggle upload from this branch.
- Source checked: https://catboost.ai/docs/en/references/training-parameters/common (accessed 2026-11-15), documenting fixed iterations/depth/rate and automatic balanced class weighting.

## Parent-authorized ensemble addition (before evaluation)

Exactly one equal-weight combination of the unsmoothed depth-6 CatBoost and unchanged current HGB (200 iterations, 31 leaves, rate .065). Both models fit the same fixed uniform sample; average probabilities with fixed .5/.5 weights; apply five-second smoothing once; calibrate only the fixed inner night. No outer-validation weight tuning. Added 2026-11-15 while depth-8 was still fitting; no ensemble result inspected before fixing this plan.
