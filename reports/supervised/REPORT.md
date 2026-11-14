# Supervised experiments

All four runs completed all three fixed night-separated folds. Every labelled second appears exactly once as outer validation. Model fitting uses a uniform sample of at most 60,000 seconds; threshold selection uses only the separate calibration night.

## Results

- **rf72**: pooled F1 0.184048; precision 0.212312; recall 0.162426; fold F1 [0.196253, 0.208915, 0.163833]; runtime 47.45 seconds.
- **hgb72**: pooled F1 0.212850; precision 0.220488; recall 0.205722; fold F1 [0.247925, 0.254694, 0.146984]; runtime 8.65 seconds.
- **hgb_enriched_stage**: pooled F1 0.363689; precision 0.419814; recall 0.320800; fold F1 [0.201037, 0.464985, 0.422159]; runtime 28.03 seconds.
- **hgb_enriched_stage_context**: pooled F1 0.580073; precision 0.634859; recall 0.533992; fold F1 [0.576495, 0.634164, 0.556564]; runtime 44.68 seconds.

## Exact methods

- RF72: original 72 per-second measurements; RandomForestClassifier with 100 trees, depth 16, minimum leaf 10, square-root feature selection, balanced_subsample class weights, two workers, random seed 42 plus fold index.
- HGB72: same 72 measurements; HistGradientBoostingClassifier with 150 iterations, 15 leaves, learning rate 0.1, L2 regularization 1, minimum leaf 30, balanced class weights, no early stopping, seed 42 plus fold index.
- Enriched+stage: 126 columns. Per channel: log1p standard deviation, RMS, peak-to-peak range and mean absolute adjacent-sample difference; six log10 relative-power bands [0.5,4), [4,8), [8,12), [12,16), [16,30), [30,45) Hz. Demean each one-second window and use Hann taper before FFT. Six one-hot sleep stages (-1,0,1,2,3,4). Same HGB parameters.
- Enriched+stage+context: 366 columns. Adds past-30-second means and differences from these means for the 120 non-stage measurements. Excludes current second from past mean; pads before night start with first-second measurements. Same HGB parameters.
- Cutoff candidates: 201 calibration-score quantiles; choose largest calibration F1 using shared harness. Actual selected cutoff and all split IDs are in each JSON.

## Checks and limitations

- Shape, finite features, raw RMS correspondence, stage one-hot encoding, identical base columns, zero initial context difference and correct exclusion of current second passed. See feature_checks.json.
- These are exploratory model comparisons. The winning choice was made after seeing outer-fold results, so its reported cross-validation score is not an unbiased estimate of a final selected system.
- Only one calibration night per fold makes cutoffs unstable. The no-context enriched model had fold-0 cutoff 0.9897, high precision 0.880 and low recall 0.113 despite average precision 0.551.
- The 60,000-second uniform fit sample deliberately speeds comparison and retains the natural class imbalance. All validation seconds are evaluated. No supervised preprocessing is fitted on validation or test.
- Temporal context uses signals only within each recording. Expert stages are supplied by the competition for both train and test nights. No hard wake mask was applied.
- Source was optimized while the process was running to reuse base-feature caches when building context. This changes I/O only; numeric expressions and feature order are identical. Subsequent imports passed checks on the same cached results.

## Reproduce

Run `.venv/bin/python -u experiments/supervised.py > logs/supervised.log 2>&1` from the project root. Pass any of the four experiment names as arguments to run a subset. Exact estimator settings are included in each result JSON. Full outer predictions are stored alongside each JSON.
