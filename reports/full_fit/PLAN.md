# V2: training budget only

Frozen comparison: unchanged multiscale combined502 features, full-night label-free robust normalization,5/15/30/60s previous/future context, HGB200/leaves31/lr0.065 and centered5-second smoothing. No other model/feature/cutoff tuning.

New configuration configs/cv_fullfit_v2.json retains exact V1 whole-night fit/calibration/validation memberships and seeds42/43/44. It defines two budget arms: control60k uniform sample without replacement and all_fit_seconds (cap281520, exceeding every fit-night count, hence all available rows; randomized fitting row order). Full calibration and every validation second retained;201-quantile calibration-only cutoff and >= decisions unchanged.

Rerun all-negative/all-positive/random-prevalence untrained references under V2. Rerun prior champion as V2 control60k. Train all-fit alternative under V2. V2 is a separate development comparison; do not add full-fit scores to historical V1 scoreboard.

Only if all-fit pooled F1 exceeds rerun V2 control, train all fitting seconds from nights0–8 with seed42; calibrate night9, never refit afterward; verify all145260 test identifiers in sample order. No Kaggle upload.

No external data/model or new dependency. Shared evaluator and original configs/cv.json remain unchanged; evaluator CONFIG is overridden only in this script's process. Exact source and V2 protocol hashes recorded.
