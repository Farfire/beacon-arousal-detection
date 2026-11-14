# CatBoost round 2

All three planned variants completed fixed three-fold evaluation. Every labelled second appears once as outer validation; only fit nights provide the 60,000-second sample and only calibration nights determine cutoffs.

## Results

- **catboost_context_d6**: pooled F1 0.583428, precision 0.663547, recall 0.520572; fold F1 [0.590625, 0.632423, 0.54696]; 48.16 seconds.
- **catboost_offline_d6**: pooled F1 0.609755, precision 0.543741, recall 0.694012; fold F1 [0.695289, 0.636468, 0.524085]; 78.93 seconds.
- **catboost_offline_d7**: pooled F1 0.549082, precision 0.435739, recall 0.742119; fold F1 [0.719497, 0.622458, 0.404443]; 81.81 seconds.

## Methods and exact settings

- CatBoost combines successively fitted decision trees. All variants use Logloss, Balanced automatic class weights, L2 leaf penalty 5, two CPU threads, border_count=64, random_strength=1, Bernoulli bootstrap with subsample=0.8, use_best_model=False, no evaluation set or random early stopping, seeds 42/43/44 by fold. All remaining explicitly supplied parameters are in each result JSON.
- Causal context variant: the existing 366 enriched features; 400 iterations, tree depth 6, learning rate 0.08.
- Offline depth-6 variant: 526 features; 500 iterations, depth 6, learning rate 0.07.
- Offline depth-7 variant: 526 features; 400 iterations, depth 7, learning rate 0.08.
- Offline features preserve all 366 original columns and add 160 columns: centered 11- and 31-second means plus current-minus-mean differences for 40 compact signal measurements. These 40 are mean and standard deviation over the eight EEG channels for each of ten measurements, mean over two EOG channels, and all ten chin-EMG measurements.
- The full recording is available for offline competition inference, so ±5/±15 seconds of signal context are used. This is unsuitable for zero-delay real-time deployment. Labels never enter these features; each recording is processed independently.
- Exact calibration cutoffs, split IDs, feature specification, software versions, source hashes, and metrics are in JSON. Complete predictions remain local and are excluded from Git.

## Interpretation and limitations

- Offline context helps, but cutoff transfer varies strongly between nights. Compare pooled F1 and fold variation rather than the strongest single fold.
- Model selection uses these folds, so the best result is exploratory and not an unbiased final estimate. No Kaggle score was used for these choices, and no submission was uploaded.
- All feature checks passed: 526 finite values per second, original 366 columns unchanged, centered ±5/±15 means match direct calculation, and current-minus-short-mean columns match exactly.

## Reuse

From the project root, run `.venv/bin/python -u experiments/catboost_round2.py > logs/catboost_round2.log 2>&1`. Supply experiment names as optional arguments to run subsets. Install `experiments/catboost_requirements.txt` in addition to shared requirements.

Import `features(record, offline=True)` for both offline variants; use `builder(seed, iterations=500, depth=6, learning_rate=.07)` or `builder(seed, iterations=400, depth=7, learning_rate=.08)` as appropriate. Use `features(record, offline=False)` and default builder for causal366.

## Primary sources

- [Official CatBoostClassifier API](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier): estimator interface and prediction probabilities.
- [Official common training parameters](https://catboost.ai/docs/en/references/training-parameters/common): tree iterations/depth, learning rate and class-weight controls.
- CatBoost 1.2.10 installed from official PyPI, Apache-2.0 license.
