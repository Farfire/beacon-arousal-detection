# Spectral windows — results,2026-11-18

Fixed original V1 protocol (`configs/cv.json`, unchanged),exactly60000 uniformly sampled fit seconds per fold; seed42+fold; two CPU threads per experiment. Full281520 validation seconds across10 whole nights. These repeatedly reused nights are exploratory development data, not an untouched test set.

## Decision

ZERO Kaggle submissions. No promoted/deployed model or final-test refit. The preregistered4s-HGB/CatBoost equalweight blend is a useful lead, but its +0.006962 pooledF1 is small and night8 loses0.066465; night0 also loses0.013422. The .81 public target is unmeasured. Retain existing local/public champions. No auth, quota, resource or scoring blocker.

## Complete fixed comparison

F1 balances precision (fraction of alerts correct) and recall (fraction of true positive seconds detected). Pooled F1 is computed once from pooled decisions, never a mean of foldF1. Below, folds are0/1/2; exact per-night F1/precision/recall are in each resultJSON and comparison.json.
- `rf72_control`: pooledF1 **0.184048**, precision0.212312, recall0.162426; foldF1 0.196253, 0.208915, 0.163833; cutoffs 0.490120, 0.559685, 0.443558.
- `contextual_hgb_control`: pooledF1 **0.580073**, precision0.634859, recall0.533992; foldF1 0.576495, 0.634164, 0.556564; cutoffs 0.915781, 0.757699, 0.864799.
- `hgb_control`: pooledF1 **0.743295**, precision0.826363, recall0.675402; foldF1 0.723095, 0.755378, 0.765144; cutoffs 0.584818, 0.574882, 0.562073.
- `catboost_control`: pooledF1 **0.741658**, precision0.715682, recall0.769591; foldF1 0.753547, 0.675931, 0.767129; cutoffs 0.524601, 0.343556, 0.575615.
- `ensemble_control`: pooledF1 **0.747288**, precision0.822733, recall0.684517; foldF1 0.724629, 0.758703, 0.773018; cutoffs 0.613757, 0.577441, 0.563443.
- `welch4`: pooledF1 **0.729424**, precision0.694067, recall0.768578; foldF1 0.725733, 0.664742, 0.771314; cutoffs 0.566375, 0.254743, 0.312867.
- `welch8`: pooledF1 **0.732910**, precision0.690311, recall0.781112; foldF1 0.739283, 0.656436, 0.775859; cutoffs 0.413746, 0.236755, 0.513870.
- `bandpass_welch4`: pooledF1 **0.737579**, precision0.694345, recall0.786555; foldF1 0.737869, 0.673952, 0.773244; cutoffs 0.552133, 0.274084, 0.284818.
- `welch4_blend`: pooledF1 **0.754249**, precision0.761450, recall0.747183; foldF1 0.729623, 0.766706, 0.778243; cutoffs 0.600983, 0.552973, 0.325496.
- `welch8_blend`: pooledF1 **0.741174**, precision0.728050, recall0.754779; foldF1 0.747710, 0.668219, 0.781238; cutoffs 0.528933, 0.288692, 0.542311.
- `bandpass_welch4_blend`: pooledF1 **0.739922**, precision0.704093, recall0.779592; foldF1 0.737853, 0.675931, 0.778651; cutoffs 0.592406, 0.300935, 0.313699.

The three added-spectrum HGB models alone lose versus public-champion HGB:4s .729424,8s .732910,bandpass4s .737579 versus .743295. Spectral averaging and filtering do not solve fold1 overprediction. The4s blend improves all three folds by .004994/.008003/.005224 over the local-champion ensemble and8/10 nights; night8 precision 0.629128 with recall 0.968709 shows excess alerts. Other two blends regress overall. No weights, thresholds or settings were changed after viewing validation results. Eleven fixed configurations imply multiple comparisons; the best observed result is not independent confirmation.

![Pooled scores and per-night changes](comparison.png)

## Calibration and normalization limits

Cutoffs use the unchanged shared201-quantile grid on calibration nights only and >= decisions with first-maximum tie breaking. Calibration/validation probabilities are saved independently for each night. For4s blend, fold cutoffs .600983/.552973/.325496; on calibration night9, the best cutoff for individual contiguous thirds varies roughly .18–.52 depending on fold. Those thirds share a recording and are descriptive only, not independent-night reliability evidence. No thresholds were selected using validation or public scores. Multi-night calibration changes were deliberately not reopened after V3/V4 negative results.

The documented full-night label-free normalization/future-context exception is retained, including independently normalized new72 bandpower measurements. It uses whole unlabeled validation/test nights, not fit-derived normalization, and supports offline complete-record inference only. All feature/filter processing stays within each recording. Filtering affects appended features only; original502 dimensions are identical. Exact bands, padding, Welch segments, filter order/response, models and licenses were recorded in PLAN.md before implementation. No external data/weights downloaded.

## Verification and provenance

- Preregistration commit773c4ed; implementationd968432. Branch `experiment/2026-11-18-spectral-windows`; original champion script copies byte-identical to their source branches. No merge into main.
- Seven fitted model families x3folds =21 planned fits;11 scored configurations. Three additional identical CatBoost audit refits recover all resolved defaults and reproduce every calibration/validation probability exactly; they are not new experiments or changed fitting budgets. Resolved defaults, actual sampled row/positive counts, sample-index hashes, versions, settings/defaults, runtimes and warnings retained in resultJSON/defaults supplement.
- All five control pooledF1 values reproduce historical originalV1 scores to1e-14. No fit warnings, failed fits or unfinished configurations.
- `audit.json`:11 results, all281520 seconds, target/row/coverage identity, pooled/fold/per-night metrics, calibration-only grids, saved >= decisions, fixed blend identities, protocol/source hashes and30 new feature-file hashes verified. Original502 features and appended normalization verified exactly.
- Current complete data audit passed:15recordings,12channels,250Hz,281520labels,145260sampleIDs, notebook/loader/CSV alignment. No original data/baseline changes. Full per-second scores, labels/predictions, feature caches and all local data symlinks remain ignored and are not pushed.
- Parent inspected sources/code/state. Commis gathered official sources; second reviewed supplied window/calibration math (its local filesystem reads were unavailable). All acted-on facts verified by parent.

## Live Kaggle check

At2026-11-18 run start, best publicF1 **.74500**, latest **.65459**, FARFIRE rank **9**, four successful historical submissions, no new submissions. Leaderboard: https://www.kaggle.com/competitions/beacon-biosignals-arousal-detection-challenge-2026/leaderboard . Quota dialog: "You have 5 submissions remaining today. This resets in an hour." This is only an observed notice, not an inferred reset timestamp. Strict user maximumONE per Kaggle day including manual remains in force; any future upload requires a fresh live history/quota/reset check. No checked submission CSV was produced because the promotion gate was not met.

## Next hypothesis

Keep the4s blend as an unpromoted lead. Seek compatible new labelled nights for independent evaluation before promotion. For the next bounded originalV1 experiment, preregister short-window versus preceding30s spectral contrasts (detecting a frequency change rather than appending absolute bandpowers), with frozen HGB/both-champion controls and the same grid. Do not tune night8-specific cutoffs or reopen arbitrary calibration-pair searches. Do not repeat this absolute4s/8s/filter ablation without a new hypothesis.

## Reproduce from the idea branch

```sh
.venv/bin/python experiments/spectral_windows.py
.venv/bin/python experiments/spectral_windows_catboost_defaults.py
.venv/bin/python experiments/spectral_windows_audit.py
.venv/bin/python experiments/spectral_windows_report.py
```

Local data/baseline caches must be present; new candidate features are rebuilt when absent. Scripts force two CPU threads. `spectral_windows.py --self-check` checks alignment, frequency bands, zero input, filtered sine waves, tied cutoffs and split isolation.
