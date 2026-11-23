# Spectral slope compatibility gate — 2026-11-23

Stopped the proposed30–45Hz classifier ablation before fitting: every sampled EEG block/channel pair failed the frozen bandwidth gate. No new predictive score, no champion promotion, ZERO Kaggle submissions.

## Measured evidence

Inspected32 evenly spaced30-second blocks from each of10 training nights:9,600 unique recording seconds,2,560 EEG block/channel pairs. All12 supplied channels were inspected; target/stage labels and test signals were not read. Welch4s Tukey alpha=.5,2s overlap,.25Hz bins, no added filtering. All2,560 EEG pairs had median PSD35–45Hz / median PSD25–30Hz below.01. Overall median ratio0.000402702447 (approximately1/2,483). Per-night median ratios range0.000231653–0.000691985. Median normalized power falls from.233575 at34Hz to.000583524 at37Hz, inside the proposed slope interval. All slopes are finite, but positive power alone does not establish usable neural bandwidth.

This is consistent with strong frequency-selective attenuation; acquisition hardware/filter response is UNKNOWN. Do not call35Hz an established device cutoff. Ordinary diagnostic30–45Hz slopes are unusually steep (per-night/channel medians roughly−22.7 to−27.8), so calling this a neural1/f estimate would be unsupported. EMG correlations are saved per channel/night as descriptive diagnostics; temporal dependence and filtering prevent a causal interpretation. No EMG-removal model was fitted.

![Aggregate bandwidth diagnostic](bandwidth.png)

## Decision and validation

The frozen gate was90% of EEG pairs below.01; observed100%. Gate was written before the full scan, after four exploratory excerpts revealed the issue: this is descriptive confirmation, not independent discovery. No replacement band, channel subset, threshold, classifier, ensemble or smoothing rule was tuned. Original configs/cv.json and champions remain unchanged. Zero fitted models; no pooled/fold/night F1 exists for this audit. This is a compatibility result, not a negative classifier experiment.

Synthetic power-law, gain-invariance, zero/nonpositive/nonfinite-power checks passed. Independent explicit tapered Fourier spectra reproduced one real block per night; independent least-squares regressions reproduced3,840 slopes across all12 channels. All10 cache hashes, gate calculations and aggregate curve reproduced. Exact starts/settings/versions/source hashes/runtime in audit.json; verification.json records the checks. Full sampled spectra remain ignored in cache; only aggregate diagnostics are published. No warnings, failed or unfinished fits. No external data, models or paid compute.

See PLAN.md for primary sources, licenses and prior hypothesis. This audit uses a fixed ordinary regression as a diagnostic, not a reproduction of the paper's full artifact rejection and residual trimming. Source findings about broad sleep states do not establish microarousal-event detection.

Reproduce using the root project .venv/bin/python on experiments/spectral_slope_audit.py, then the same command with --verify. Data symlinks are local ignored dependencies. Sampled block hashes allow checking identical input without publishing signals. Acquisition metadata supplied here contain250Hz sampling but no documented transfer function.

## Live status and next step

Chrome check2026-11-23: best public F1 .74500; latest .65459; FARFIRE rank11; four successful historical submissions, none recent. F1 balances false alarms and missed arousal seconds. Quota exact notice: "You have 5 submissions remaining today. This resets in 16 hours." User limit remains ONE per Kaggle day including manual uploads, with a fresh check before any future upload. Target.81 remains unmeasured.

Next: establish original DOD acquisition/resampling/filter response before returning to high-frequency slopes. Do not simply narrow the interval on these results; any lower-frequency aperiodic proposal requires primary-method review and a separate plan accounting for oscillatory peaks. Independent labelled arousal-night provenance is still unresolved. Keep registry-preservation fix57033d7 unmerged; avoid unsafe main refresh_registry.py. No competing campaign/process was found; repository remains private and user files/baseline history remain intact.
