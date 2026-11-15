# Preregistered calibration V3 — 2026-11-16

Hypothesis: one-night F1 cutoff selection can be sensitive to night identity; adding an independent calibration night may reduce this sensitivity. This is an exploratory development protocol, not an untouched test.

Plan fixed before training: preserve original validation nights; reserve lowest-index original fit night as second calibration night. Fit uniform60k, seed42+fold, two CPU threads, no refit. Rerun RF72 original reference, contextual HGB former champion, multiscale smoothed HGB public champion, depth6 CatBoost, and derive fixed equal-weight HGB/CatBoost local champion from their probabilities. Existing scripts copied verbatim from commits8b6f547/0c5f3cc (no merges). Features retain documented offline full-night label-free normalization/future context exceptions.

For each model compare: original single-night cutoff control; two-night pooled F1 maximum; worst-night F1 maximum. Use shared201 quantiles and >=; first maximum wins ties. Record full curves, each calibration night's own optimum and cross-night transfer, full validation predictions and per-night/pooled/fold metrics. No model/threshold chosen using validation or leaderboard. No upload unless compelling matched-protocol evidence, improved per-night behavior and reliable calibration; this diagnostic alone does not warrant submission.

Scope: new script/config/results only; no shared evaluation edits or callers changed. No external data/models downloaded.

Sources accessed2026-11-16 (before implementation):
- https://scikit-learn.org/stable/modules/classification_threshold.html — official docs, BSD3-Clause project license https://github.com/scikit-learn/scikit-learn/blob/main/COPYING. Quote: "You should never use the same data for training the classifier and tuning the decision threshold". Motivation: separate fit/calibration data; inspect objective curves. No code/weights copied from website.
- https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html — official docs, same license. Quote: "K-fold iterator variant with non-overlapping groups." Motivation: entire nights stay separate. Our fixed two-night holdout is not GroupKFold.

Campaign overlap check: no experiment/training process; existing Kaggle chat notLoaded, no active campaign in recent app inventory. Repo PRIVATE. User's strict ONE/day overrides old five/day rules. Live history: four prior successful submissions, no upload this run; best0.74500, latest0.65459; rank now7. Upload dialog did not expose a quota/reset notice; neither is inferred from Paris midnight. Any upload requires fresh readable quota/reset evidence.

## Diagnostic addendum after observing HGB results
Single- and two-night201-quantile grids differ. HGB pooled two-night cutoff sometimes improves even the original calibration night beyond its own-grid optimum. After a second-agent review, add a posthoc diagnostic: maximize single-original-night F1 on the same pooled201 grid as pooled-two. This isolates calibration-objective changes from candidate-grid changes without validation-driven cutoff selection, further training or submission promotion. Run for all five model families, save predictions/metrics separately. Also rerun all three untrained references under V3.
