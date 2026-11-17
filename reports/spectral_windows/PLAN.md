# Preregistered spectral-window ablation — 2026-11-18

## Hypothesis and bounded scope
Original V1 `configs/cv.json` is unchanged: whole-night fit/calibration/validation, uniform 60000 fit seconds, seed 42+fold, full validation seconds, two CPU threads. Results are exploratory development scores on repeatedly reused nights, not untouched test estimates. No validation-selected settings, thresholds, model budgets, blend weights or postprocessing.

Append channel-major six relative log10 bandpowers (72 dimensions) and their independently label-free whole-night median/IQR normalized copies (72) to the existing 502 multiscale features (646 total). Bands remain [.5,4),[4,8),[8,12),[12,16),[16,30),[30,45) Hz, denominator [.5,45). No amplitude replacement. Fixed variants:
1. `welch4`: four-second window centered at second s+.5, one four-second Hann periodogram (Welch nperseg=1000, noverlap=500, nfft=1000).
2. `welch8`: eight-second centered window, Welch averages three four-second Hann periodograms with 50% overlap. This tests spectral averaging/context, NOT finer frequency resolution than welch4 (both .25 Hz bins).
3. `bandpass_welch4`: fourth-order Butterworth .5–45 Hz, SOS, forward/backward odd-extension filtering independently per whole recording/channel, then identical welch4. The filter applies to all 12 channels for additional bandpowers only; original amplitude/EMG/ECG features remain. Bandpass prototype order4 becomes order8, forward/backward magnitude squares response. No causal/real-time claim.

For even windows at250Hz: start at s*250-(W*250-250)//2, with repeated endpoint sample padding (375 or875 samples per side). One feature vector per original target second, no cross-night mixing. Full-night normalization of added features retains documented existing label-free offline exception: median/IQR min .05, clip[-12,12]. Future context and zero-phase filtering require complete recordings. No labels influence features.

Controls rerun: RF72, contextual HGB150, public-champion multiscale HGB200, CatBoost600 depth6, fixed equalweight HGB/CatBoost local champion. Candidates use unchanged HGB200 parameters and 5s nearest-edge probability smoothing. Also derive a preregistered equalweight blend of each candidate with the unchanged CatBoost control, with separately calibrated thresholds. Total seven trained families x three folds=21 fits; eleven scored configurations. Three untrained original V1 references are retained from audited main artifacts rather than relabelled as new experiments. No external data/weights or new dependencies.

Cutoffs: shared unique201 quantiles of calibration scores only; >=; first maximum. Save all calibration and validation probabilities/labels locally, per-night decisions, threshold curves, calibration segment diagnostics (three contiguous thirds, descriptive only), exact estimator settings/defaults, sample hashes, protocol/source hashes, versions, runtimes and warnings. No calibration-block tuning. Audit all281520 seconds and pooled/fold/per-night F1, precision, recall. Controls must reproduce historical V1 metrics before candidate comparison.

Submission gate: strong pooled and consistent fold/night improvement over both matched champions, stable calibration diagnostics; small/uncertain gains imply ZERO uploads. If a candidate qualifies, recheck live history/quota/reset, never more than ONE upload per Kaggle day including manual, checked sample identifiers/order/binary values/hash. Never optimize on public scores. No automatic merges.

## Sources and rights checked before implementation
Accessed2026-11-18 Europe/Paris (2026-11-17 UTC at run start).
- https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html — official: “Estimate power spectral density using Welch’s method.” Overlapping Hann periodograms motivate fixed4s/8s estimates. Use explicit arguments to avoid version-dependent defaults.
- https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.butter.html — official digital filter design; SOS preferred for general-purpose filtering. Motivates removing drift/out-of-band signal before spectral estimates.
- https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html — official: “A forward-backward digital filter using cascaded second-order sections.” Motivates offline filtering without phase lag; whole-night edge effects recorded.
- https://scipy.org/faq/ and https://github.com/scipy/scipy/blob/main/LICENSE.txt — SciPy BSD-3-Clause, installed dependency, no source copying beyond API usage. No external signals or pretrained models; channel/sample/target compatibility is exact (12,250Hz,1Hz output) using original competition files. No potential external dataset overlap introduced.

Imported champion scripts are byte-identical copies from multiscale8b6f547 and normalized-catboost0c5f3cc branches, for a self-contained executable idea branch. Existing shared utilities untouched. Reuse existing ignored baseline/enriched/multiscale caches with source hashes recorded; all new caches/predictions ignored. Main receives registry/docs only.
