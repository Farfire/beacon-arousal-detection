# Preregistered alternate calibration pairs — 2026-11-17

Hypothesis: the V3 residual gain was specific to calibration-night identity. Reserve the highest-index original fit night instead of the lowest, preserving outer validation: pairs [8,7], [9,8], [9,7]. Version V4 explicitly; new fit nights mean no direct V1/V3 score comparisons.

Before training: rerun RF72, contextual HGB, multiscale HGB public champion, depth6 CatBoost, derive fixed equalweight local champion. Three objectives on identical pooled201 quantile grid: original-night F1, pooled-two F1, minimum-night F1; first maximum wins, >= decisions. Uniform60k, seed42+fold, two threads, unchanged estimator/features and offline label-free full-night normalization/future context exceptions. No refit after calibration. Three untrained references rerun. Save full local scores/predictions, pooled/fold/night metrics, cutoffs, curves, settings, warnings, versions and hashes. No parameter selection using validation or Kaggle. At most 12 fold fits, 18 results. No promotion unless convincing improvement beyond one fold with reliable per-night behavior; otherwise zero submissions.

Scope: isolated new scripts/config/aggregate results, copied existing dependencies from V3 commit8480f35, no shared utility changes or exports/callers affected. Assert self-checks cover tied scores, empty positives, disjoint whole-night sets and shared-grid objectives. No external models/data/dependencies downloaded. Existing caches reused without alteration.

Sources accessed 2026-11-17 before implementation:
- https://scikit-learn.org/stable/modules/classification_threshold.html — official guidance: "You should never use the same data for training the classifier and tuning the decision threshold". Motivates held-out calibration, separate from fitting and outer validation.
- https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html — "K-fold iterator variant with non-overlapping groups." Motivates whole-night separation; this fixed protocol does not use GroupKFold.
- https://github.com/scikit-learn/scikit-learn/blob/main/COPYING — BSD 3-Clause. No website code copied or weights used.

No competing experiment processes or indexed active ideas at startup. Repository verified private. Strict one submission per Kaggle day including manual; fresh history/quota/reset required before any upload. Original data and baseline history preserved.
