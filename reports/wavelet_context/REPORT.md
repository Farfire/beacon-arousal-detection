# Spectral, wavelet and smoothing experiments

All four runs completed on the identical three-fold night-separated protocol in configs/cv.json. Every labelled second (281,520 total) was evaluated once. Per-fold thresholds were chosen only on the separate calibration night. The model was fitted on 60,000 uniformly sampled seconds from fit nights, without refitting on calibration data.

## Results

- **hgb_combined_context**: pooled F1 0.52529; precision 0.59851; recall 0.46803; pooled average precision 0.57216. Fold F1: 0.50777, 0.58112, 0.51465. Runtime 17.64 seconds (first run includes feature extraction).
- **hgb_combined_smooth5_context**: pooled F1 0.54270; precision 0.45450; recall 0.67338; pooled average precision 0.65172. Fold F1: 0.61180, 0.63813, 0.46364. Runtime 17.02 seconds (first run includes feature extraction).
- **hgb_spectral_context**: pooled F1 0.28178; precision 0.20311; recall 0.45993; pooled average precision 0.33513. Fold F1: 0.34208, 0.45192, 0.22887. Runtime 38.04 seconds (first run includes feature extraction).
- **hgb_wavelet_context**: pooled F1 0.44571; precision 0.58255; recall 0.36093; pooled average precision 0.49925. Fold F1: 0.36650, 0.54233, 0.47842. Runtime 8.94 seconds (first run includes feature extraction).

F1 balances false alarms and missed events; precision is the fraction of detected seconds that are truly arousal; recall is the fraction of true arousal seconds detected. Average precision summarizes ranking quality across detection cutoffs. Pooled cross-fold average precision should be interpreted cautiously because scores come from separately fitted models.

## Exact settings

- Model for every run: HistGradientBoostingClassifier(loss="log_loss", learning_rate=0.08, max_iter=120, max_leaf_nodes=15, max_depth=None, min_samples_leaf=30, l2_regularization=2.0, max_bins=127, early_stopping=False, class_weight="balanced"); fold seeds 42, 43, 44; two threads. Other estimator parameters remain scikit-learn 1.7.2 defaults.
- Spectrum: demean each channel-second; log1p squared FFT magnitude at 1–40Hz; average eight EEG channels; concatenate current, exclusively previous 30-second mean, and current-minus-past. Repeat first second for unavailable history. 120 columns.
- Wavelets: exact orthonormal Haar transform; symmetric end pad each 250-sample second to 256; five detail levels plus final approximation. Log1p mean squared coefficients. Average within eight EEG and two EOG channels, retain chin EMG and ECG separately (24 columns); concatenate current, preceding 30-second mean and change (72 columns). No external package was needed.
- Every variant includes six one-hot expert sleep-stage columns [-1,0,1,2,3,4]. Feature counts: spectral126, wavelet78, combined198.
- Smoothed run: fixed five-second centered moving average of probabilities using scipy.ndimage.uniform_filter1d(mode="nearest"). Each night is scored separately; no boundary mixing. This uses two future seconds, valid for offline full-night predictions, not strictly online detection. Threshold separately recalibrated on calibration night.
- Calibration: choose maximum F1 among 201 empirical score quantiles, matching shared harness. No cutoff or smoothing width was selected from outer-night results.

## Checks and interpretation

- Passed targeted numerical checks: previous-window mean arithmetic at beginning and after 30 seconds; a constant signal has zero Haar detail energies and expected final approximation energy. Source compiles; full runs verify finite inputs, matching target lengths, and unique coverage of each night-second.
- Combined wavelets and spectrum outperform either alone for pooled F1. The fixed smoothing experiment improves ranking but transfers poorly on fold 2, demonstrating threshold sensitivity and cross-night differences.
- These are exploratory comparisons on only ten nights, not an unbiased final estimate after choosing the best experiment. The original 0.205 validation F1 and 0.165 public score use different data/protocol and are not directly comparable.
- No Kaggle submissions were made. No external data/models downloaded. Raw data remained untouched.

## Reproduce

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=src .venv/bin/python -u experiments/wavelet_context.py
```

Run names can be supplied as arguments: spectral wavelet combined combined_smooth5. Detailed JSON files contain thresholds, folds, night-level metrics, and protocol. Each corresponding _predictions.csv contains all outer-night scores and predictions.

Source SHA256: d485bb70543de8f59df37c0a9460c7380d7f1582fbac9ce29aa268d22a285d99
