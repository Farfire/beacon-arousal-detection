# Calibration V3 outcome — 2026-11-16

Completed12 fitted fold models across four families, one derived ensemble, three calibration objectives each, five posthoc common-grid controls and three untrained references:23 audited results. No fit warnings. Full calibration/validation scores and per-second predictions remain local/ignored. All281520 validation seconds, pooled/fold/per-night metrics, binary decisions and source hashes verified.

## Matched V3 results

- rf72: single_control F1 0.214729, single_common_grid F1 0.201950, pooled_two F1 0.188748, worst_two F1 0.192350.
- contextual_hgb: single_control F1 0.584553, single_common_grid F1 0.583858, pooled_two F1 0.574627, worst_two F1 0.583858.
- multiscale_hgb: single_control F1 0.734219, single_common_grid F1 0.755399, pooled_two F1 0.763057, worst_two F1 0.763057.
- catboost_depth6: single_control F1 0.738273, single_common_grid F1 0.758527, pooled_two F1 0.763939, worst_two F1 0.763939.
- equalweight_ensemble: single_control F1 0.741151, single_common_grid F1 0.760223, pooled_two F1 0.765591, worst_two F1 0.768513.

F1 combines precision (how often detections are correct) and recall (how many actual arousal seconds are found). These are exploratory development results on reused nights, not untouched-test estimates.

## Interpretation and decision

Moving a fit night to calibration changes training data; V3 scores must not be presented as direct improvements over historical V1 .743295/.747288 champions. Within-V3 objective comparisons do use identical fitted models.

The initial public-champion-family increase .734219 to .763057 partly reflects different201-quantile candidate grids. With the same pooled201 grid, single-night objective yields .755399. The residual .007658 comes only from fold1 (nights1,4,7); folds0/2 choose identical cutoffs. CatBoost and ensemble show the same one-fold pattern. Worst-night ensemble .768513 is descriptive, not a promoted candidate. Reference RF and contextual boosting do not show a consistent two-night benefit. Individual-night optimum cutoffs remain sensitive to calibration-night identity.

ZERO submissions: residual gains after grid control are small and concentrated in one fold; reliability across alternative night pairs is untested. No final competition artifact was trained. Public best live-verified0.74500, rank7; latest0.65459. Existing history has four successful uploads. Quota/reset notice not exposed by live upload dialog, so no reset inferred and future submission requires fresh verification. Strict ONE/day policy persisted on main.

## Next hypothesis

Predeclare alternative whole-night calibration pairs, rerun references and bothchampions under a separately versioned protocol, keep candidate grids identical within each paired objective comparison, and check whether gains persist beyond fold1. Do this before longer spectral-window/filter candidates or any submission. No external data or weights downloaded.

Reproduce: from idea worktree run the project venv python experiments/calibration_v3.py, then calibration_v3_references.py and calibration_v3_grid_check.py. Local ignored cache/data links point to preserved originals; no links or arrays are published. See PLAN.md for preregistration, dated sources/license and offline feature exceptions. See failures.json for corrected incomplete initial attempt; only successful full-run results indexed.
