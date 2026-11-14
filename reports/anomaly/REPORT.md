# Anomaly detection experiments — completed 2026-11-14

All four experiments ran the three shared whole-night folds in `configs/cv.json`, predicting every second of all ten labelled nights exactly once (281,520 seconds). Models and preprocessing saw only fit-night data. The decision cutoff was selected on the separate calibration night, never on outer validation labels.

## Results

- **Context-change autoencoder, bottleneck 8: pooled F1 0.15869.** This is the strongest anomaly variant tested.
- Original-feature autoencoder, bottleneck 8: pooled F1 0.13840.
- Original-feature autoencoder, bottleneck 3: pooled F1 0.11626.
- DBSCAN with eight PCA components: pooled F1 0.11841.

F1 balances false alarms and missed arousals. These are exploratory model-comparison scores, not an independent final test. None is compared directly against the old 0.16500 Kaggle score: the datasets and evaluation procedures differ.

## Exact method

All experiments first draw a uniform sample of at most 60,000 fit seconds using seed 42 + fold number, discard labelled arousal seconds, then sample at most 20,000 normal seconds for the autoencoders or 6,000 for DBSCAN. Thus these are **semi-supervised anomaly detectors**: labels identify the normal training examples. Each detector has a fit-only StandardScaler; transformed values are clipped to [-8, 8].

The first two autoencoders use the original 72 cached amplitude/frequency features. They reconstruct their own input using scikit-learn MLPRegressor with hidden layers [32,8,32] or [24,3,24], ReLU activation, Adam optimiser, batch size 256, learning rate 0.001 and 35 passes through the training sample. Weight regularisation alpha is 0.001 and 0.01 respectively. Reconstruction mean-squared error is the anomaly score. Every autoencoder reached the 35-pass limit without convergence; these are bounded first experiments rather than fully converged optimisations. All library defaults and exact per-fold estimator parameters are saved in result.json.

The fourth autoencoder uses [32,8,32] and alpha 0.001, but sees 48 **context-change features**: current value minus the preceding 30-second mean for log(1 + standard deviation), log(1 + signal range), strongest frequency and power-weighted mean frequency on each of 12 channels. Each night is processed independently and the beginning is padded with its first second. This deliberately looks for sudden shifts.

DBSCAN uses fit-only PCA (a compression into eight coordinates) with whitening, min_samples 15 and eps equal to the 90th percentile of fit normal samples' distance to their fifteenth neighbour. DBSCAN does not support new-example prediction. The explicitly defined test anomaly score is distance to the nearest fitted core point, divided by eps. This tests proximity to learned dense normal regions; it is not a native DBSCAN predict operation. Each fold's fitted eps, core count, noise fraction and cluster count is recorded.

For all variants, the cutoff search is 201 quantiles from 0 to 1 of calibration scores; choose the cutoff with highest calibration F1 and flag a second when score >= cutoff. No temporal smoothing or awake-stage gating is applied.

## Files and reproduction

- Run all four: `.venv/bin/python -u experiments/anomaly.py`
- Run one: `.venv/bin/python -u experiments/anomaly.py --only autoencoder_context8`
- `summary.json`: pooled results.
- `<experiment>/result.json`: exact parameters, library versions, fit/calibration/validation split, fold/night metrics, convergence warnings and verification evidence.
- `<experiment>/predictions_night_<record>.npz`: target, anomaly score, prediction, second and fold for each validation night.
- `run_aligned.log`: final complete runs of all four with shared cutoff grid. Earlier `run.log` and `context_run.log` used the superseded cutoff convention. `summary_pre_alignment.json` preserves the superseded comparison.

Validation audit passed: every recording appears once, labels match original arrays, each saved prediction matches its fold's cutoff, and pooled F1 was independently recomputed from all saved predictions.

## Interpretation and next steps

Anomalies include recording artifacts and normal sleep-stage transitions as well as arousals. Reconstruction error or isolation from a normal cluster therefore does not directly identify the desired event. The contextual variant improves on the original features but still has many false alarms. Before expanding these models, compare them with supervised context/sleep-stage models under the same cross-validation protocol. Further anomaly ideas (not tested here) include stage-conditional normal models, richer time-frequency inputs, longer autoencoder training, and temporal postprocessing calibrated on inner nights.

## Cutoff alignment rerun

All four experiments were rerun after aligning cutoff selection exactly to the shared evaluator: quantiles linspace(0,1,201) and score >= cutoff. Current result files and summary contain the aligned results. Source and protocol hashes are recorded per result.
