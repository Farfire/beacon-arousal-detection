# Frozen plan: complementary wavelet/multiscale features

Reference: multiscale combined_smooth5, pooled exploratory F1 0.7432950191570882.

All three candidates retain the exact 502 reference features, HGB200/31-leaf/lr0.065 settings, 5-second centered smoothing, and configs/cv.json whole-night folds, seeds42/43/44, uniform60000 fitting seconds, full calibration/validation, 201-quantile inner cutoff grid and >= convention.

1. haar_compact: append24 normalized grouped Haar log energies and current minus exclusive30-second past/future means (574 total).
2. haar_context: append24 normalized Haar energies, exclusive5/30-second past/future means and changes (718 total).
3. haar_spectral: haar_compact plus seven normalized spectral summaries and their5/30-second past/future means and changes (637 total). Spectral summaries: Shannon entropy and six log fast/slow band ratios. The cached source stores a mean of EEG log1p power; inversion gives a geometric-power summary, explicitly not arithmetic EEG mean power.

Uses existing wavelet_context component caches; no redundant raw-signal reading when cached. Five Haar detail energies and final approximation use symmetric250-to256 padding. EEG and EOG channels averaged in their groups; EMG/ECG separate.

Offline only: full-night label-free median/IQR normalization and future context are deliberately used within each night. No validation labels or fitted cross-night preprocessing. Exploratory development scores because these nights were used in previous model selection.

No external source/model/data/dependency introduced. Implementation basis: existing experiments/wavelet_context.py and experiments/multiscale.py.

Execution note: the first launch redirected output before the owned result directory existed and failed before Python started; directory created and identical command rerun. No fit failure.

Do not commit cache, model, raw data, environment/symlinks or full predictions. No Kaggle upload. Best candidate gets final fit only if it meaningfully exceeds reference locally.
