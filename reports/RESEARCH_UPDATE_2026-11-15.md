# Beacon research update 15 November 2026

Verified public Kaggle F1: **0.74500**; rank **6** at the latest check. Original public F1 was0.16500. Latest team display name: FARFIRE.

Logged **42 completed configurations and controlled reruns**, including reference predictions. Best original-protocol exploratory local model: **normalized_catboost_hgb_equalweight**, pooled F1 **0.747288**. The public and local scores use different data and must remain separate.

## What worked

- Per-night label-free normalization plus raw signal measurements and multiscale past/future context produced the largest improvement. The published multiscale model uses502 inputs and fixed5-second smoothing. This is offline detection, not a low-latency real-time system.
- A fixed equal-weight CatBoost/HGB probability blend improved all three original-protocol validation folds. We chose equal weights before running the test; no ensemble weights or cutoffs were tuned on public scores.

## Original protocol results

F1 balances false alarms and missed arousal seconds. Every labelled second of each complete validation night is scored. Thresholds use only separate calibration nights. The same60k uniform fit sample/seeds and night partitions are used for directly comparable supervised runs. Anomaly fit-row caps are explicitly different and recorded.

- **normalized_catboost_hgb_equalweight** — pooled F1 0.747288; fold F1 0.725/0.759/0.773. Branch `experiment/2026-11-15-normalized-catboost`, commit `0c5f3cc5`.
- **hgb_multiscale_combined_smooth5** — pooled F1 0.743295; fold F1 0.723/0.755/0.765. Branch `experiment/2026-11-14-multiscale`, commit `8b6f547c`.
- **hgb_multiscale_combined_smooth5_wakegate** — pooled F1 0.743295; fold F1 0.723/0.755/0.765. Branch `experiment/2026-11-14-multiscale`, commit `8b6f547c`.
- **hgb_smooth5_closing_opening3** — pooled F1 0.742360; fold F1 0.719/0.759/0.766. Branch `experiment/2026-11-15-event-duration`, commit `114bb14b`.
- **hgb_smooth5_opening3** — pooled F1 0.741821; fold F1 0.718/0.757/0.767. Branch `experiment/2026-11-15-event-duration`, commit `114bb14b`.
- **normalized_catboost_depth6** — pooled F1 0.741658; fold F1 0.754/0.676/0.767. Branch `experiment/2026-11-15-normalized-catboost`, commit `0c5f3cc5`.
- **hgb_multiscale_combined** — pooled F1 0.730927; fold F1 0.701/0.734/0.765. Branch `experiment/2026-11-14-multiscale`, commit `8b6f547c`.
- **hgb_haar_context_smooth5** — pooled F1 0.727934; fold F1 0.728/0.639/0.787. Branch `experiment/2026-11-15-wavelet-multiscale`, commit `35104ab0`.
- **normalized_catboost_depth8** — pooled F1 0.727367; fold F1 0.722/0.673/0.771. Branch `experiment/2026-11-15-normalized-catboost`, commit `0c5f3cc5`.
- **hgb_haar_compact_smooth5** — pooled F1 0.726576; fold F1 0.726/0.663/0.772. Branch `experiment/2026-11-15-wavelet-multiscale`, commit `35104ab0`.
- **hgb_haar_spectral_smooth5** — pooled F1 0.722242; fold F1 0.728/0.664/0.748. Branch `experiment/2026-11-15-wavelet-multiscale`, commit `35104ab0`.
- **hgb_multiscale_normalized** — pooled F1 0.703710; fold F1 0.693/0.639/0.753. Branch `experiment/2026-11-14-multiscale`, commit `8b6f547c`.
- **catboost_offline_d6** — pooled F1 0.609755; fold F1 0.695/0.636/0.524. Branch `experiment/2026-11-14-catboost`, commit `4a78b7a0`.
- **catboost_context_d6** — pooled F1 0.583428; fold F1 0.591/0.632/0.547. Branch `experiment/2026-11-14-catboost`, commit `4a78b7a0`.
- **hgb_enriched_stage_context** — pooled F1 0.580073; fold F1 0.576/0.634/0.557. Branch `main`, commit `fcf2d01e`.
- **catboost_offline_d7** — pooled F1 0.549082; fold F1 0.719/0.622/0.404. Branch `experiment/2026-11-14-catboost`, commit `4a78b7a0`.
- **hgb_combined_smooth5_context** — pooled F1 0.542700; fold F1 0.612/0.638/0.464. Branch `main`, commit `fcf2d01e`.
- **hgb_combined_context** — pooled F1 0.525291; fold F1 0.508/0.581/0.515. Branch `main`, commit `fcf2d01e`.
- **conv46_causal31_e12** — pooled F1 0.522796; fold F1 0.608/0.626/0.437. Branch `experiment/2026-11-14-temporal`, commit `2ba8ac1e`.
- **conv46_causal31_e40** — pooled F1 0.468083; fold F1 0.630/0.674/0.344. Branch `experiment/2026-11-14-temporal`, commit `2ba8ac1e`.
- **hgb_wavelet_context** — pooled F1 0.445712; fold F1 0.367/0.542/0.478. Branch `main`, commit `fcf2d01e`.
- **hgb_enriched_stage** — pooled F1 0.363689; fold F1 0.201/0.465/0.422. Branch `main`, commit `fcf2d01e`.
- **hgb_spectral_context** — pooled F1 0.281781; fold F1 0.342/0.452/0.229. Branch `main`, commit `fcf2d01e`.
- **dbscan_context_pca8_q70_min15** — pooled F1 0.230966; fold F1 0.241/0.199/0.235. Branch `experiment/2026-11-14-anomaly-refinement`, commit `91eaccd1`.
- **hgb72** — pooled F1 0.212850; fold F1 0.248/0.255/0.147. Branch `main`, commit `fcf2d01e`.
- **dbscan_context_pca8_q95_min30** — pooled F1 0.211471; fold F1 0.221/0.175/0.216. Branch `experiment/2026-11-14-anomaly-refinement`, commit `91eaccd1`.
- **dbscan_context_pca16_q95_min30** — pooled F1 0.196374; fold F1 0.198/0.178/0.202. Branch `experiment/2026-11-14-anomaly-refinement`, commit `91eaccd1`.
- **rf72** — pooled F1 0.184048; fold F1 0.196/0.209/0.164. Branch `main`, commit `fcf2d01e`.
- **autoencoder_context8** — pooled F1 0.158688; fold F1 see exact result JSON. Branch `main`, commit `f7e048b`.
- **autoencoder_context8_iter150** — pooled F1 0.157230; fold F1 0.171/0.141/0.145. Branch `experiment/2026-11-14-anomaly-refinement`, commit `91eaccd1`.
- **autoencoder_context16_iter300** — pooled F1 0.153665; fold F1 0.181/0.117/0.110. Branch `experiment/2026-11-14-anomaly-refinement`, commit `91eaccd1`.
- **autoencoder_8** — pooled F1 0.138396; fold F1 see exact result JSON. Branch `main`, commit `f7e048b`.
- **dbscan_pca8** — pooled F1 0.118405; fold F1 see exact result JSON. Branch `main`, commit `f7e048b`.
- **autoencoder_3** — pooled F1 0.116257; fold F1 see exact result JSON. Branch `main`, commit `f7e048b`.
- **all_positive** — pooled F1 0.054585; fold F1 0.074/0.029/0.056. Branch `main`, commit `fcf2d01e`.
- **random_prevalence** — pooled F1 0.028353; fold F1 0.034/0.017/0.031. Branch `main`, commit `fcf2d01e`.
- **all_negative** — pooled F1 0.000000; fold F1 0.000/0.000/0.000. Branch `main`, commit `fcf2d01e`.

## Separate V2 training-budget experiment

Only the fit budget changes: the unchanged502-feature/smoothed model is rerun with60k sampled seconds versus every fitting second. Same night partitions, seeds, model settings, full validation and inner-calibration cutoff selection. Reference predictions and60k champion were rerun; the control reproduced0.743295 exactly. These results are shown separately from the historical V1 ranking.

- v2_control60k: F1 **0.743295**.
- v2_all_fit_seconds: F1 **0.733524**.
- v2_all_positive: F1 **0.054585**.
- v2_random_prevalence: F1 **0.028353**.
- v2_all_negative: F1 **0.000000**.

All-fit training used148,290/171,420/160,710 seconds across the folds and scored0.733524, below the60k control. More fitting seconds did not improve this fixed pipeline, so no all-fit test artifact was submitted.

## Coverage of the presentation ideas

- Amplitude: minimum/maximum, standard deviation, RMS, peak-to-peak and line length were implemented. RMS summarizes signal energy; line length measures consecutive-sample changes.
- Frequency: per-second spectra, six band powers, fast/slow ratios and spectral entropy were evaluated. Spectral entropy summarizes how spread out signal power is across frequencies.
- Wavelets: Haar energies at several scales, current-vs-past changes, future context and combinations with the best model were tested. The latest additions did not beat the champion.
- Hypnogram: expert sleep-stage inputs were used. Data audit found no positive labels in58,620 wake seconds; a wake-exclusion ablation did not change the best model’s binary outputs.
- Sudden changes: preceding/following5/15/30/60-second means and current-minus-context features were implemented.
- Event duration: all868 labelled events last at least3seconds. Two fixed duration/gap filters were tested;912 threshold-equivalence checks passed. Both slightly reduced pooled F1.
- Random guessing and all-positive/all-negative references were run before interpreting trained scores.
- Autoencoders: bottlenecks3/8/16, raw or context-change features,35/150/300 iteration limits. The wider300-limit model converged by the optimizer criterion without warnings, but did not improve arousal detection.
- DBSCAN: dimensionality reduction8/16, density-neighbor counts15/30 and multiple radius rules were tested. Best contextual detector reachedF1 0.230966, well below supervised models.
- Neural temporal model: a real learned causal convolution network was trained for12CPUepochs and40GPUepochs. Neither beat the engineered-feature model. These are bounded small neural tests, not an exhaustive search over large networks.
- Pretrained models: DeepSleep, DeepSleep2 and U-Sleep compatibility/licensing/overlap routes were researched using author sources. No checkpoint was downloaded or claimed as evaluated; absent respiratory signals, montage details and weight rights need explicit adaptation/audit. No LoRA experiment or paid GPU training was performed.

## Data and validation checks

All15 nights,12 channels and250Hz samples were checked; all samples are finite. All281,520 training labels exactly agree between NumPy arrays and CSV tables. All145,260 submission identifiers match the template exactly. The supplied original walkthrough’s channel-first layout, one-label-per-second and identifier formula match the implementation.

Saved model predictions, original labels, full night/second coverage and metrics were independently checked. The ensemble model was reloaded and reproduced every submitted prediction exactly. Main evaluation tests pass. No validation labels were used for model fitting or feature adaptation. Full-night normalization uses unlabeled data independently within each recording and is disclosed.

## Limits and next work

These folds have been reused to compare many models and were partly explored before the campaign; all local scores are exploratory development evidence. A single calibration night causes cutoff-transfer instability. The next priority is a separately versioned comparison with multiple inner calibration nights, followed by longer-window/bandpass preprocessing or a compatible pretrained encoder. Revalidate the reference and champion whenever the protocol changes. Do not claim0.81+ until actually measured.

## Repository and daily work

Private repository: https://github.com/Farfire/beacon-arousal-detection. Main stores shared evaluation, rules, global index and aggregate snapshots. Substantial ideas retain their own branches; no automatic merges were made. Raw signals, labels, feature caches, model binaries and full predictions remain local.

Daily research automation is configured ACTIVE for00:00 Europe/Paris. Read AGENTS.md, RULES.md, TODO.md and reports/research_index.json. Verify live Kaggle quota before uploading; local midnight does not necessarily reset the five-submission allowance. Exact submission hashes, public scores and timestamps are in logs/submissions.jsonl.

Exact per-run parameters, thresholds, fold/night results and source commits are in reports/registry_runs/ and research_index.json. Code stays on the referenced branch. Sources and pretrained feasibility are on the temporal branch at reports/temporal/PRETRAINED_FEASIBILITY.md.

## Latest submission outcome

Latest submitted model normalized_catboost_hgb_equalweight scored public F1 0.65459; retained best is 0.74500. The ensemble's small local gain did not transfer to the public test. No weights or thresholds were retuned against that result. Its cause is not established; single-night cutoff transfer remains a known development limitation.
