# Alternate calibration pairs V4 — 2026-11-17

Completed at 2026-11-17T02:11:47.933279+01:00. Preregistered eebc359, 12 fitted fold models, five families including derived ensemble, 15 trained-model objective results plus three untrained references. No fit warnings. Audit passed all 18 results over all 281520 validation seconds, with per-night labels/coverage, pooled/fold/night metrics, calibration-only common-grid cutoffs, >= decisions, protocol/source hashes and local prediction hashes.

## Matched comparisons

- rf72 — single_common_grid: 0.177996, pooled_two: 0.197341, worst_two: 0.210221.
- contextual_hgb — single_common_grid: 0.540603, pooled_two: 0.570834, worst_two: 0.540603.
- multiscale_hgb — single_common_grid: 0.742066, pooled_two: 0.740800, worst_two: 0.740800.
- catboost_depth6 — single_common_grid: 0.738008, pooled_two: 0.740361, worst_two: 0.723923.
- equalweight_ensemble — single_common_grid: 0.743934, pooled_two: 0.743999, worst_two: 0.743999.

F1 balances precision (fraction of detections correct) and recall (fraction of actual arousal seconds detected). Scores above are pooled from all predictions, never averaged fold scores. These reused nights are exploratory development data.

## Decision and limitations

No candidate promoted; ZERO submissions. Multiscale HGB pooled-two loses 0.001267 relative to matched single-night objective. Its fold1/2 F1 each rises slightly but pooled F1 falls: fold-average improvement is not pooled improvement. Night4 loses .069421 and night2 .056923; night8 gains .069861. CatBoost gains .002353, only fold1. Equalweight ensemble gains only .000065, only fold1, while night4 loses .051101. Worst-night CatBoost drops to .723923. Reference gains do not establish a consistent benefit for stronger families.

The alternate pairs [8,7], [9,8], [9,7] were selected by highest-index original fit night, without reading validation outcomes. Every objective uses the identical pooled201 grid and same fitted scores. V4 changes fit composition; do not compare raw V4 numbers with V1/V3 as causal evidence of calibration gains. Source implementations copied verbatim from V3 commit8480f35, no shared utility changes. Uniform60k fit sampling, seed42+fold, two threads, existing full-night label-free normalization and future context retained. No final-test refit or artifact. No external models/data downloaded.

Live Kaggle checked 2026-11-17: best .74500, latest .65459, FARFIRE rank7, four successful historical uploads. Dialog: "You have 5 submissions remaining today. This resets in a day." User maximum remains ONE/day including manual uploads; none made. No authentication or quota blocker. The .81 goal remains unmeasured.

## Next hypothesis

Calibration benefit does not persist reliably across the two prescribed night-pair schemes. Pause additional pair/threshold searches on these reused validation nights. Next: preregister a small longer-window spectral/bandpass feature ablation under unchanged configs/cv.json, rerun both champion families and references, and choose cutoffs only on calibration nights. Seek new labelled nights for an untouched final evaluation.

Reproduce using the project venv: experiments/calibration_v4.py, experiments/calibration_v4_references.py, then experiments/calibration_v4_audit.py. Full per-second scores/predictions and caches remain ignored locally. Aggregate JSON files include full settings/defaults, runtime, versions, fit/calibration/validation nights, hashes and calibration reliability curves. Sources/license/access date are in PLAN.md.
