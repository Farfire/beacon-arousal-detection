# Experiments index

One row per approach, in chronological order. F1 = pooled F1 of the arousal class over all validated seconds under the V1 protocol (`configs/cv.json`) unless the row says otherwise. Details live in each approach README.

| # | Approach | Date | Best dev F1 | Kaggle public | Status |
|---|---|---|---|---|---|
| 01 | [First baseline: Random Forest on 72 signal statistics](approaches/01_baseline_rf72/README.md) | 2026-11-14 | n/a (validated on nights 8-9 only) | 0.16500 | Dropped (superseded) |
| 02 | [Reference scores and supervised models (HGB, Random Forest, sleep stage and context)](approaches/02_references_supervised/README.md) | 2026-11-14 | 0.5801 (hgb_enriched_stage_context) | 0.60577 | Dropped (superseded by multiscale) |
| 03 | [Wavelet and spectral context features](approaches/03_wavelet_context/README.md) | 2026-11-14 | 0.5427 (hgb_combined_smooth5_context) | not submitted | Dropped |
| 04 | [Anomaly detection: autoencoder and DBSCAN](approaches/04_anomaly_autoencoder_dbscan/README.md) | 2026-11-14 | 0.2310 (best: DBSCAN, context PCA8, q70) | not submitted | Dropped (negative result) |
| 05 | [Multiscale offline context HGB (public champion)](approaches/05_multiscale_hgb/README.md) | 2026-11-14 | 0.7433 (hgb_multiscale_combined_smooth5) | 0.74500 | Kept: best verified Kaggle score |
| 06 | [CatBoost on 72 features and context](approaches/06_catboost/README.md) | 2026-11-14 | 0.6098 (catboost_offline_d6) | not submitted | Dropped |
| 07 | [Causal temporal Conv1D network](approaches/07_temporal_conv1d/README.md) | 2026-11-14 | 0.5228 (conv46_causal31_e12) | not submitted | Dropped (negative result) |
| 08 | [Haar wavelet and spectral additions to the multiscale model](approaches/08_wavelet_multiscale/README.md) | 2026-11-15 | 0.7279 (hgb_haar_context_smooth5) | not submitted | Dropped (below champion 0.7433) |
| 09 | [Duration morphology rules after smoothing](approaches/09_event_duration/README.md) | 2026-11-15 | 0.7424 (hgb_smooth5_closing_opening3) | not submitted | Dropped (slightly below champion) |
| 10 | [Normalised CatBoost and HGB/CatBoost equal-weight ensemble](approaches/10_normalized_catboost_ensemble/README.md) | 2026-11-15 | 0.7473 (normalized_catboost_hgb_equalweight) | 0.65459 | Dropped: better locally, worse on Kaggle |
| 11 | [All fit-night seconds versus 60,000 sampled seconds (V2)](approaches/11_full_fit_budget/README.md) | 2026-11-15 | 0.7433 (60k control) vs 0.7335 (all fit seconds) | not submitted | Dropped (more data did not help) |
| 12 | [Two calibration nights per fold (V3)](approaches/12_calibration_v3/README.md) | 2026-11-16 | 0.7685 (worst-two ensemble; protocol V3, not comparable with V1) | not submitted | Dropped (diagnostic, not promoted) |
| 13 | [Alternate calibration-night pairs (V4)](approaches/13_calibration_v4/README.md) | 2026-11-17 | 0.7440 (pooled-two ensemble; protocol V4) | not submitted | Dropped (no robust benefit) |
| 14 | [Longer spectral windows and band-pass filtering](approaches/14_spectral_windows/README.md) | 2026-11-18 | 0.7542 (welch4_blend) | not submitted | Dropped (unpromoted lead) |
| 15 | [Spectral change contrasts versus the preceding 30 seconds](approaches/15_spectral_contrasts/README.md) | 2026-11-20 | 0.7558 (contrast_blend) | not submitted | Dropped (inconsistent across folds) |
| 16 | [Spatial EEG agreement (median and spread across channels)](approaches/16_spatial_agreement/README.md) | 2026-11-21 | 0.7498 (spatial_context) | not submitted | Dropped (two folds regressed) |
| 17 | [Mastoid-referenced derivation pooling](approaches/17_mastoid_pooling/README.md) | 2026-11-22 | 0.7502 (mastoid_blend) | not submitted | Dropped (gain too small) |
| 18 | [30-45 Hz spectral slope compatibility audit](approaches/18_spectral_slope_audit/README.md) | 2026-11-23 | n/a (audit, no model fitted) | not submitted | Dropped (feasibility gate failed) |
| 19 | [Acquisition lineage and named-channel audit](approaches/19_acquisition_provenance/README.md) | 2026-11-24 | n/a (audit, no model fitted) | not submitted | Done (information only) |
| 20 | [Peak and background spectral separation (FOOOF) feasibility](approaches/20_spectral_parameterization/README.md) | 2026-11-25 | n/a (feasibility audit, no model fitted) | not submitted | Dropped (feasibility gates failed) |
| 21 | [Arousal morphology and spectral background analysis](approaches/21_arousal_morphology/README.md) | 2026-11-26 | 0.7063 (past30_context_centered) | not submitted | Analysis; model not promoted |
| 22 | [Temporal feature queue and DINOv2 candidate rescoring](approaches/22_temporal_queue/README.md) | 2026-11-26 | 0.7763 (offline_rich_three_seeds_blend25) | not submitted | Exploratory, not promoted |
| 23 | [Channel ablations, interactions and model fusion](approaches/23_channel_montage/README.md) | 2026-11-26 | 0.7841 (queue_plus_unet_all) | not submitted | Exploratory, not promoted |
| 24 | [External PhysioNet pilot with Beacon-trained trees](approaches/24_external_pilot/README.md) | 2026-11-26 | 0.0335 external pooled F1 (best of six variants) | not submitted | Dropped (negative result) |
| 25 | [Nested search recovery](approaches/25_research_recovery/README.md) | 2026-11-27 | 0.7738 (nested_queue_25pct) | not submitted | Exploratory, not promoted |
| 26 | [DINOv2 adapters on spectrograms (best local score)](approaches/26_dino_adaptation/README.md) | 2026-11-27 | 0.7987 (strong_dino_robust_lora) | not submitted | Exploratory best; not promoted (reused development nights) |
| 27 | [Sampled-label duration prior](approaches/27_duration_prior/README.md) | 2026-11-28 | not run | not submitted | Awaiting frozen score banks |
| 28 | [Bounded BiTCN and BiGRU on multiscale V1 features](approaches/28_temporal_multiscale/README.md) | 2026-12-01 | 0.7353 (blend_champ_bitcn502; AP 0.8518) | not submitted | Dropped (thresholded F1 below champion; AP improved) |
| 29 | [Regularized BiTCN with calibration-only temperature scaling](approaches/29_regularized_temporal/README.md) | 2026-12-02 | 0.7404 (champion blend; AP 0.8306) | not submitted | Dropped (below champion F1 and AP) |
| 30 | [Fit-night-standardized logit blending with moderate-schedule BiTCN/BiGRU](approaches/30_logit_blend/README.md) | 2026-12-03 | 0.6965 (primary z-logit BiTCN; prob BiGRU AP 0.8506) | not submitted | Dropped (regressed all pairs vs probability blending) |

## Extended research archive

The [extended research archive](https://github.com/Farfire/beacon-arousal-detection/blob/5e68fac030ff7eec6a6131b097bc0b985d3839e9/reports/extended_research/RESULTS.md) preserves decoder, spectrogram and difficulty-weighting analyses alongside the external pilot. The best decoder score (0.792536) was selected from 18 combinations on the same development nights and was not promoted. The nested grid and split rotations were incomplete; the later [recovery](approaches/25_research_recovery/README.md) is a separate, completed follow-up. The archive report identifies companion branch revisions and local-only artifacts.

## Ideas not tested yet

| Idea | Why | Source |
|---|---|---|
| Candidate verifier with start/end boundary regression, frozen proposals | 145 of 157 fully missed events are touched by existing proposals, so a verifier could recover them | [FINDINGS.md](reports/FINDINGS.md) |
| Soft duration prior | Only the plan exists, see approach 27 | [27](approaches/27_duration_prior/README.md) |
| Evaluation on independent labelled nights | All V1 scores reuse the same 10 nights; provenance of compatible external nights is unresolved | [FINDINGS.md](reports/FINDINGS.md) |
| External pretraining or externally recalibrated model | Direct transfer failed (approach 24); pretraining untested, rights unchecked | [24](approaches/24_external_pilot/README.md) |

Rule: the Kaggle public score is never used to choose parameters. The authoritative machine-readable registry is [`reports/research_index.json`](reports/research_index.json).

## Completion log
- **2026-12-03 01:21** — Completed approach 30 (`experiment/2026-12-03-logit-blend`, commit `967a2e5`): fit-night-standardized logit blending with moderate-schedule BiTCN/BiGRU under unchanged V1. All 3 controls matched exact historical F1 (`0.7433`, `0.7417`, `0.7473`), independent audit passed (`reports/logit_blend/audit.json`), and standardized logit blending regressed every tested pair (primary `zlogit_blend_champ_bitcn` F1 `0.6965`, AP `0.8345` vs champion `0.7473`/`0.8463`; `prob_blend_champ_bigru` reached AP `0.8506` / F1 `0.7288`). Dropped; no promotion and zero Kaggle submissions (live Kaggle check blocked behind locked screen).
- **2026-12-03 21:01 CET** — Scheduled evening review of the current week (2026-12-01–07) and previous week (2026-11-24–30). No separate weekly report files exist; `reports/EXPERIMENT_REPORT.md` is an older cumulative report, while `EXPERIMENTS.md` and `logs/PROGRESS.md` contain the recent dated records. Reviewed commits from both weeks, including approaches 28–30, the duration-prior artifact audit, and the November feasibility/provenance/recovery records; their supported outcomes and conclusions were already recorded in the index, progress log, result reports, and `reports/FINDINGS.md`. No missing supported finding or unrecorded active Beacon agent work was identified; no separate report was created.
- **2026-12-04 01:04 CET** — Scheduled research preflight only. No competing Beacon process or active training job was found. Duration-prior evaluation was blocked because required continuous pre-hysteresis DINO/temporal score banks were not present; available queue/U-Net decoder exports were binary decisions. Kaggle CLI was unavailable and unauthenticated leaderboard/submission endpoints returned HTTP 404, leaving current score/history/quota/reset unverified. No hypothesis was evaluated, no candidate promoted, and no submission made; see [progress](logs/PROGRESS.md#2026-12-04--scheduled-research-preflight) and [approach 27](approaches/27_duration_prior/README.md).

- 2026-12-05 01:04 CET: Reviewed the MESA arousal model; required nasal pressure is absent from Beacon, so no model was evaluated. [Finding](reports/FINDINGS.md#mesa-arousal-model-requires-an-unavailable-nasal-pressure-channel).
- **2026-12-07 01:05 CET** — Scheduled preflight rechecked retained artifacts and Kaggle access. The preregistered duration-prior inputs and matching controls remain missing; CUA browser host/native Chrome bridge and web leaderboard access were unavailable, so current score/history/quota/reset could not be verified. No training, scored evaluation, promotion or submission; [progress](logs/PROGRESS.md#2026-12-07--scheduled-research-preflight).

- **2026-12-09 01:09 CET** — Scheduled preflight found the preregistered duration-prior replay still blocked by missing continuous score banks and matching controls. Kaggle leaderboard, account history and quota could not be verified through CUA or the web tool. No training, scored evaluation, promotion or submission; [progress](logs/PROGRESS.md#2026-12-09--scheduled-research-preflight).
- **2026-12-09 12:48 CET** — Public-visibility audit across all 34 `origin` branches (112 commits, 969 blobs): no raw data, model weights, full predictions, or secrets/tokens found; flagged competition/course sharing rules (`RULES.md` requires private), internal automation/audit docs (`reports/GITHUB_HEALTH_AUDIT_2026-11-28.md`, `docs/DAILY_AUTOMATION_PROMPT.md`, `logs/PROGRESS.md`), local `/Users/` paths, historical `student-cs.fr` commit metadata, missing license/branch protection, and disabled GitHub secret scanning.
- **2026-12-10 01:06 CET** — Scheduled preflight again found the preregistered replay blocked by missing continuous score banks and controls. Restored the repository to private visibility and verified it; Kaggle remained inaccessible through CUA, native Chrome accessibility and the web tool, so current score/history/quota/reset are unknown. No training, scored evaluation, promotion or submission; [progress](logs/PROGRESS.md#2026-12-10--scheduled-research-preflight).

- **2026-12-11 01:05 CET** — Scheduled research preflight only. The duration-prior replay remains blocked because exact continuous DINO/temporal scores and matching band-only controls are absent. Kaggle could not be verified (CUA browser host unavailable, native Chrome AX timeout, official page inaccessible via web reader). No model evaluation, promotion, or upload; `.81` remains unmeasured.

- **2026-12-11 18:07 CET** — Reviewed the friend’s proposed GRU/CNN/U-Net ensemble against approaches 23, 26 and 28–30 and drafted an overnight research prompt. GPU access verified; no experiment launched or new score measured. [Review](reports/FINDINGS.md).
- **2026-12-11 18:10 CET** — Configured repository for public hosting: updated `RULES.md` and `docs/DAILY_AUTOMATION_PROMPT.md` to allow public visibility (and removed local macOS path), replaced 3 broken `.worktrees/` links in `reports/FINDINGS.md` with pinned GitHub commit URLs, removed unrelated cross-repo audit `reports/GITHUB_HEALTH_AUDIT_2026-11-28.md`, added MIT `LICENSE`, verified 3/3 unit tests and 0 broken links, switched `Farfire/beacon-arousal-detection` back to `public`, and enabled GitHub secret scanning, push protection, Dependabot alerts/security updates, and `main` force-push/deletion protection.
