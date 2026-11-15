# Experiment to-do list

- [x] Preserve original raw data and first submitted baseline.
- [x] Create project-wide rules and experiment layout.
- [x] Establish identical three-fold evaluation by entire night, with separate calibration nights.
- [x] Re-evaluate random guessing and original signal-feature baseline.
- [x] Subagent: amplitude, frequency, sleep-stage and temporal-context supervised models.
- [x] Subagent: wavelets, spectral changes and temporal smoothing.
- [x] Subagent: anomaly detection with autoencoder and DBSCAN.
- [x] Compare all results, audit leakage and record exact settings and limitations.
- [x] Refit selected approach and produce a checked submission file.
- [x] Deliver report, reproducible commands and complete experiment log.

New Kaggle uploads are not used to choose parameters; local validation drives selection.

## Follow-ups

- [ ] Test multiple inner calibration nights before further parameter tuning.
- [ ] Seek new labelled nights for a genuinely untouched final evaluation.
- [ ] Extend autoencoder training beyond 35 iterations and monitor convergence.
- [x] Publish validated improvements: contextualHGB .60577 then multiscaleHGB .74500; ensemble .65459 did not improve the retained best.

## Daily research workflow

- [x] PrivateGitHub repository, mainresearchindex, isolatedideabranches and standingRULES.md.
- [x] Daily00:00Europe/Paris automation configuredACTIVE.
- [x] Verify all15nights/12channels/250Hz and bothlabelrepresentations.
- [x] Extendedautoencoder/DBSCAN, temporalConv1D, normalizedCatBoost, multiscale/wavelet/duration and fullfitbudget experiments logged.
- [ ] Compare multipleinnercalibration nights under a newversionedprotocol; rerun bothchampions and references.
- [ ] Evaluate longer spectralwindows/bandpassfiltering after fixingcalibration controls.
- [ ] Auditcompatible localpretrainedencoder rights/channels/sourceoverlap before anydownload/fine-tuning.
