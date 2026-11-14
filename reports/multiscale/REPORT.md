# Multiscale offline-context round

Four runs completed with identical configs/cv.json, seeds42/43/44 and 60,000 uniformly sampled fit seconds per fold. All281,520 labelled seconds appear once in outer validation; calibration nights supply thresholds and are never used for model fitting. No Kaggle uploads.

## Results

- **hgb_multiscale_combined**: pooled F1 **0.73092683**, precision 0.75160514, recall 0.71135587, average precision 0.81846128; fold F1 0.70119/0.73438/0.76489; 502 features; runtime 75.4s (includes any feature-cache creation).
- **hgb_multiscale_combined_smooth5**: pooled F1 **0.74329502**, precision 0.82636307, recall 0.67540195, average precision 0.84104393; fold F1 0.72309/0.75538/0.76514; 502 features; runtime 79.77s (includes any feature-cache creation).
- **hgb_multiscale_combined_smooth5_wakegate**: pooled F1 **0.74329502**, precision 0.82636307, recall 0.67540195, average precision 0.84194596; fold F1 0.72309/0.75538/0.76514; 502 features; runtime 63.01s (includes any feature-cache creation).
- **hgb_multiscale_normalized**: pooled F1 **0.70371050**, precision 0.68037825, recall 0.72869984, average precision 0.81082173; fold F1 0.69282/0.63937/0.75265; 382 features; runtime 51.02s (includes any feature-cache creation).

F1 balances false alarms and missed arousals. Precision is the fraction of detected seconds truly arousal; recall is the fraction of arousal seconds detected. Pooled means concatenating all outer predictions, not averaging fold scores.

## Exact features and settings

- Enriched inputs:12 channels×10 per-second measurements. Four amplitudes: log1p standard deviation, root-mean-square, peak-to-peak range and mean absolute successive difference. Six frequency bands [0.5,4),[4,8),[8,12),[12,16),[16,30),[30,45)Hz: log10(relative power+1e-6), using channel-second demeaning, Hann taper and real FFT at250Hz. Raw code is existing experiments/supervised.py.
- Normalize each of120 measurements per entire night: subtract night median, divide by max(night interquartile range,0.05), clip to[-12,12]. This is label-free offline per-night adaptation at both training and inference. Unlike train-fitted global normalization, it deliberately uses all unlabeled seconds of each validation/test night; it never uses their target labels or statistics pooled across held-out recordings.
- Six one-hot expert sleep-stage columns. Their supplied values are available for evaluation nights too.
- Sixteen grouped normalized measurements: means of all10 EEG measurements over8 EEG channels; means of EOG standard deviation and line length over2 EOG channels; all4 EMG amplitudes.
- For each grouped measurement and each5/15/30/60-second window: exclusively preceding mean, exclusively following mean, now-minus-preceding and now-minus-following. Repeat first/last observed second at recording edges. Context stays within the same night.
- Normalized-only variant:120 normalized+6 stage+256 context=382 features. Combined variants append120 original enriched measurements, yielding502 features.
- Fixed model: HistGradientBoostingClassifier(learning_rate=0.065,max_iter=200,max_leaf_nodes=31,min_samples_leaf=35,l2_regularization=3,max_bins=127,early_stopping=False,class_weight="balanced",loss="log_loss"). Full estimator parameters including defaults and package versions are in manifest.json.
- Smoothed variant: fixed centered five-second mean of predicted probabilities, nearest-value padding. Each record scored separately; thresholds recalibrated on the separate calibration night among201 score quantiles.
- Wake-gated ablation: after smoothing, force predicted arousal probability to0 when expert stage=0. Parent audit found0 arousal labels in58,620 training wake-stage seconds; user notes proposed this hypothesis. At chosen cutoffs the gate changes no binary predictions and gives no F1 improvement. Do not assume the rule holds on other datasets.

## Selection and limits

- Best pooled F1 ties between smoothed combined variants:0.7432950191570882. Select **combined_smooth5** without the extra wake rule because gating adds no binary benefit. This is an exploratory winner selected using these folds; it is not an unbiased final model-selection estimate.
- Full-night robust statistics and future windows require offline access to a whole night. They are inappropriate for strictly streaming predictions without redesign.
- No outside model/data or extra packages downloaded. Raw data and shared evaluator stayed unchanged.

## Checks

- All four context windows passed exclusive-past/future arithmetic and boundary checks. Robust normalization passed translation-invariance and constant-input stability checks. Group dimension16 verified. Wake gate after smoothing and normalized class probabilities verified. Scripts compile.
- Shared evaluator checks finite features, matching label lengths and complete unique night-second coverage; full prediction CSVs remain local and excluded from Git.

## Reproduce

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=src .venv/bin/python -u experiments/multiscale.py normalized combined combined_smooth5 combined_smooth5_wakegate
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=src .venv/bin/python -u experiments/train_multiscale.py combined_smooth5
```

Reusable APIs: multiscale.feature_fn(variant) returns record→feature-array; multiscale.model_builder(variant)(seed) returns estimator. The selected winner is feature_fn("combined_smooth5") and SmoothedClassifier(seed).

Final-fit policy: nights0–8 supply a uniform60,000-second fit sample, seed42; night9 supplies the decision cutoff; no model refit after cutoff calibration. Final calibration F1 must not be confused with outer cross-validation F1. Final model and checked145,260-row binary submission remain local under artifacts/multiscale/combined_smooth5/.


Final fit completed and verified:145,260 rows, 6457 predicted arousal seconds, cutoff 0.29424874, runtime 22.33s. Submission SHA256:e34d30dcaf02db0a5c535bce9287b6e273a3a0b64588e8cbe59f430b76479085. Model and submission not uploaded to Kaggle.
