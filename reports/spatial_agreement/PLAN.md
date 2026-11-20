# Preregistered spatial EEG agreement — 2026-11-21

Hypothesis (inference, not established result): channel median resists isolated extremes; interquartile spread supplies spatial heterogeneity missing from the current mean EEG context. All eight supplied EEG derivations, indices0..7 as channels.csv, not independent electrodes: C3_M2,C4_M1,F3_F4,F3_M2,F3_O1,F4_O2,O1_M2,O2_M1. No exclusion, masking or channel selection after seeing results.

Three fixed variants append to the unchanged502 multiscale features:
- spatial: median and q75-q25 (NumPy linear) of each of10 normalized measurements across8 EEG channels =20; total522.
- spatial_raw: same20 normalized plus20 raw measurement summaries; total542. Raw block is columns126:246; normalized block0:120, both channel-major12x10.
- spatial_context: normalized20 plus exclusive previous/following means and now-minus-previous/now-minus-following for5s and30s =180; total682. Repeatfirst/last edges, separately within each night; no crossing nights.
Each uses original HGB200, exact installed defaults, five-second probability smoothing; each has a fixed .5/.5 blend with frozen CatBoost600 depth6. Nine new fold fits, six results; no tuning after validation.

Unchanged configs/cv.json V1: whole-night fit/calibration/validation, uniform60k rows, seeds42/43/44, two CPU threads, all281520 validation seconds, shared201 calibration quantiles and >= firstmax. Existing label-free full-night median/IQR min.05 clip[-12,12] and futurecontext offline exception explicitly retained; no real-time claim, no cross-night feature fitting. Validation nights are reused exploratory development data, not untouched testing. Fit only designated fit nights, calibrate only designated calibration nights; never refit after calibration.

Frozen controls from spectral-windows7539064: RF72, contextual HGB, original HGB public champion, CatBoost, local equalweight champion, prior unpromoted4s blend. Reaudit exact source/protocol/versions, source and feature hashes, labels, coverage, sampled row hashes, probability files, calibration and all metrics before reuse. These are cached controls, NOT new refits. Preserve score/prediction caches locally ignored. Save exact estimator settings/defaults, versions, seeds, sample counts/hashes, fit/calibration/validation identities, runtimes, warnings, source/protocol hashes, full per-night predictions and pooled/fold/night F1 precision recall.

Promotion gate: substantial consistent night/fold benefit above both champions with reliable calibration; small or uncertain gains yield ZERO submissions. Do not optimize validation or Kaggle scores. Target0.81 remains unmeasured. Live check2026-11-20 evening: best.74500, latest.65459, rank11, four successful uploads, quota5: You have 5 submissions remaining today. This resets in an hour. Refresh before any upload, strictONE per Kaggle day including manual.

## Sources and rights — accessed2026-11-20 before implementation
- https://www.mdpi.com/2624-5175/2/3/20 Chylinski et al2020, Validation of an Automatic Arousal Detection Algorithm for Whole-Night Sleep EEG Recordings. Bad-channel detection compares channel standard deviation to other channels; motivates cross-channel summaries only, not evidence for these exact median/IQR features. Article CC BY4.0. No code copied.
- https://www.lostanlen.com/wp-content/uploads/2019/12/warrick2019pmea.pdf Warrick, Lostanlen, Homsi2019 Hybrid Scattering-LSTM Networks for Automated Detection of Sleep Arousals. Spatial channel mixing and correlated EEG electrodes motivate retaining spatial information. Paper read only, no code/weights/data reuse; redistribution rights not assumed.
- https://numpy.org/doc/stable/reference/generated/numpy.quantile.html Official NumPy linear quantile definition; installed NumPy2.2.6 BSD3Clause https://github.com/numpy/numpy/blob/v2.2.6/LICENSE.txt. No dependency/download.
No external model/data download. Prior unresolved DOD-O subject overlap and PhysioNet label/montage incompatibility remain; no transfer claims. Private idea branches only, no automatic merge. Original data and untracked userfiles preserved.

Registry maintenance on separate experiment/2026-11-21-registry-preservation: preserve approved champion dictionaries and existing per-entry decision metadata. No implicit promotion of highest development F1. Regression tests cover higher unpromoted candidate and a new protocol. Main retains original executable until separately reviewed/merged.
