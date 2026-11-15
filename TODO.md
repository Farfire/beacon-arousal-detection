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

- [x] Test two inner calibration nights under versioned V3; grid confound isolated, no candidate promoted.
- [ ] Seek new labelled nights for a genuinely untouched final evaluation.
- [x] Extend autoencoder training to150/300 iterations; negative results recorded on anomaly-refinement branch.
- [x] Publish validated improvements: contextualHGB .60577 then multiscaleHGB .74500; ensemble .65459 did not improve the retained best.

## Daily research workflow

- [x] PrivateGitHub repository, mainresearchindex, isolatedideabranches and standingRULES.md.
- [x] Daily00:00Europe/Paris automation configuredACTIVE.
- [x] Verify all15nights/12channels/250Hz and bothlabelrepresentations.
- [x] Extendedautoencoder/DBSCAN, temporalConv1D, normalizedCatBoost, multiscale/wavelet/duration and fullfitbudget experiments logged.
- [x] Compare multipleinnercalibration nights under V3; bothchampions and references rerun (23 results, branch8480f35).
- [ ] Predeclare alternative calibration-night pairs with matched cutoff grids; verify gains beyond fold1 before any submission.
- [ ] Evaluate longer spectralwindows/bandpassfiltering after fixingcalibration controls.
- [ ] Auditcompatible localpretrainedencoder rights/channels/sourceoverlap before anydownload/fine-tuning.
