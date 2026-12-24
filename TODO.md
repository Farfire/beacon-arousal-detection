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
- [x] Active Orca automation scheduled daily at 01:00 Europe/Paris. The predecessor Codex automation is paused.
- [x] Verify all15nights/12channels/250Hz and bothlabelrepresentations.
- [x] Extendedautoencoder/DBSCAN, temporalConv1D, normalizedCatBoost, multiscale/wavelet/duration and fullfitbudget experiments logged.
- [x] Compare multipleinnercalibration nights under V3; bothchampions and references rerun (23 results, branch8480f35).
- [x] Alternate calibration-night pairs with matched grids tested under V4 (1904720): HGB declines, ensemble +.000065 only fold1; no promotion or submission.
- [x] Longer spectral-window/bandpass ablation under unchangedV1 completed (7539064): standalone candidates regress; fixed4s/CatBoost blend .754249 improves allfolds but remains unpromoted due small gain/night8 regression. ZERO uploads.
- [x] Short-window versus preceding30s spectral contrasts tested under unchangedV1: nine fits/six configs, best .755844 but twofolds regress; not promoted, zero uploads.
- [ ] Resolve independent labelled-night provenance and arousal labels; DOD-O/RobustSleepNet overlap remains uncertain and PhysioNet2018 labels differ. No external downloads before compatibility gate.
- [x] Spatial EEG median/spread under unchangedV1: nine fits/six configs, best .749846 with two folds regressing; no promotion, ZERO uploads.
- [x] Implement/test registry preservation on isolated branch experiment/2026-11-21-registry-preservation (57033d7), preserving approvals and decisions.
- [x] Review/integrate registry preservation branch (`a593b56`, `57033d7`): integrated into `main` with passing regression test (`tests/test_registry_preservation.py`).
- [x] Montage-aware five-mastoid-derivation pooling under unchangedV1: nine fits/six results, best fixedblend .750189198; gain too small/below prior leads, no promotion, ZERO uploads.
- [ ] Auditcompatible localpretrainedencoder rights/channels/sourceoverlap before anydownload/fine-tuning.

- [x] Audit30–45Hz slope compatibility: all2560 sampled EEG pairs show >100-fold high-band attenuation; median ratio1/2483. Stop before classifier fitting, no promotion/ZERO submissions (2026-11-23). Primary-method/license review recorded; exact acquisition filter response remains unknown.
- [x] Review DOD acquisition versus benchmark processing and named-channel order (2026-11-24): DOD-O SomnoHD250Hz; benchmark0.4–18Hz/100Hz is not export provenance. Six positions differ; mapping audited, no model changed.
- [ ] Resolve competition export/acquisition transfer function before revisiting high-frequency slopes; remains unknown after source review. External dataset/weight rights and subject mapping unresolved.
- [x] Review primary peak/background methods and audit frozen FOOOF3–30/trimmed/knee diagnostics (2026-11-25):7680 spectral fits; quality31.17% and range stability34.73% fail prespecified gates. No classifier, promotion or upload. Do not select the trimmed range/knee post hoc.
- [x] Refresh Kaggle after unlock (2026-11-25):best.74500/latest.65459/rank15/four historical uploads; quota5/reset in an hour at check. ZERO uploads; fresh checks still required before future submission.

- [x] Review bounded temporal modeling on existing502 normalized multiscale features, after inspecting prior conv46 failures; preserve V1 sampled center targets (2026-12-01, `experiment/2026-12-01-temporal-multiscale` `4534bef`): standalone BiTCN recovered `+0.1766` F1 (`0.6994`) and all five fixed tree+neural blends improved AP (`0.8463` → up to `0.8518`), but 25-epoch overfitting saturated probabilities and hurt thresholded F1 (primary `0.7353`). No promotion or upload.
- [x] Test preregistered regularized BiTCN (7 epochs, width 32, dropout 0.35, unweighted BCE) with calibration-only temperature scaling under unchanged V1 (`experiment/2026-12-02-regularized-temporal`, `e372753`): primary champion blend pooled F1 .740371/AP .830604 vs .747288/.846310; no promotion or upload. Temperature scaling alone did not improve standalone F1.
- [x] Test preregistered fit-night-standardized logit blending with moderate-schedule BiTCN/BiGRU (12 epochs, dropout 0.25, `pos_weight=neg/pos`) under unchanged V1 (`experiment/2026-12-03-logit-blend`, `967a2e5`): regressed every tested pair vs probability blending (primary `zlogit_blend_champ_bitcn` F1 .696517/AP .834509 vs champion .747288/.846310; `zlogit_hgb_catboost` F1 .746820/AP .837675; `prob_blend_champ_bigru` AP .850551/F1 .728808). No promotion or upload.
- [ ] Pause 50/50 score-level blending of standalone 502-feature BiTCN/BiGRU with the V1 tree champion; preregister a second-stage temporal model or frozen-proposal candidate verifier trained strictly on out-of-night fit-fold tree predictions.

- [x] Finish the four-family nested search and review the frozen blend. Pooled .773845 trails the recent temporal reference .784055. No promotion or upload.
- [ ] Preregister one bounded rotation with frozen temporal method and matched historical controls. Keep rotation and historical results distinct. Verify a compatible source of independent arousal labels before external evaluation.

- [ ] Recover the frozen pre-decoder score banks and saved LoRA and band-only control predictions listed in the [November 30 artifact audit](logs/PROGRESS.md#2026-11-30--duration-prior-provenance-audit). Verify provenance and exact no-prior replay on all three controls before running the preregistered duration penalty. The surviving temporal control has binary decisions only.
- [ ] Before resuming a scored campaign, recover continuous pre-hysteresis DINO/temporal score banks and matching controls; the required NPZs remain absent as of 2026-12-11. Restore authenticated Kaggle access: CUA browser host unavailable, native Chrome accessibility timed out, and the web reader could not open the leaderboard. Current score/history/quota/reset remain unverified.
- [ ] After the existing `experiment/2026-12-11-fullnight-neural` processes finish, audit its outputs and exact protocol before indexing a result; do not duplicate the run. Future heavy compute must use HubIA DGX.

- [ ] 2026-12-05 01:04 CET: Investigate an EEG/EMG-only alternative to the [MESA three-input model](reports/FINDINGS.md#mesa-arousal-model-requires-an-unavailable-nasal-pressure-channel); the published configuration requires nasal pressure absent from Beacon. Verify weights/data rights and cohort independence before downloads.
- [x] 2026-12-14 01:15 CET: Test preregistered structured temporal decoding and AASM-constrained postprocessing on frozen Candidate C neural scores (`experiment/2026-12-14-neural-decoding`, `9243fe5`): primary `C_hysteresis_aasm` reached `0.75333` V1 / `0.78835` LONO (6/10 nights, FA runs `-26%` to `-29%`, short misses `85 -> 102`); `C_wake_mask` lifted AP `+0.00574` V1 / `+0.00549` LONO (8/10 LONO nights) but pre-grid zeroing distorted the 201-quantile grid on night 3. Not promoted; ZERO submissions.
- [x] 2026-12-15 01:08 CET: Test preregistered post-threshold Wake masking and calibration grid resolution on frozen Candidate C scores (`experiment/2026-12-15-wake-postmask-calibration`, `d60f133`): primary `C_post_wake_mask` reached `0.73348` V1 (`+0.00571`, 0/10 regressed) / `0.78356` LONO (`-0.00347`, night 3 `-0.0653`), falsifying grid collapse and isolating a masked-calibration threshold shift (`0.4215 -> 0.1788`); `C_exact_pr_pointwise` reached `0.79140` LONO (`+0.00437`, 4/10 nights). Not promoted; ZERO submissions.
- [x] 2026-12-17 01:07 CET: Test preregistered zero-recalibration inference-only Wake masking and unmasked exact-PR thresholding on frozen Candidate C scores (`experiment/2026-12-17-infer-wake-mask`, `f8d8f12`): primary `C_infer_wake_mask` reached `0.73348` V1 (`+0.00571`, 6/10 improved, 0/10 regressed) and `0.79443` LONO (`+0.00740`, 8/10 improved, 0/10 regressed; night 3 flipped `-0.0653 -> +0.0052`); `C_exact_pr_infer_wake_mask` reached `0.79848` LONO (`+0.01145`) and `0.74159` V1 (`+0.01383`). Exploratory lead; ZERO submissions (live Kaggle blocked).
- [x] 2026-12-18 01:09 CET: Test preregistered calibration-only neural score fusion, multi-checkpoint (`e16+e32`) ensembling, and light temporal smoothing on frozen Candidate C scores (`experiment/2026-12-18-neural-score-fusion`, `e4ad119`): per-architecture temperature scaling lifted LONO AP `+0.00522` (`0.88901`) across systematic TCN overconfidence (`T~1.62`) vs U-Net underconfidence (`T~0.83`), but primary `C_temp_scaled_infer_wake` failed its F1 gate (`0.73144` V1 / `0.79336` LONO); `C_temp_smooth3_infer_wake` reached `0.79647` LONO (`+0.00204`, worst night `-0.0060`) at `+3` short misses. Dropped; ZERO submissions (live Kaggle & HubIA DGX SSH blocked).
- [x] 2026-12-19 01:40 CET: Test preregistered masked `0.5 * BCE + 0.5 * Soft-Dice` full-night neural training on `enriched_v1` (`experiment/2026-12-19-bce-dice-neural`, `3df9242`, 52 fits on MPS): `TCN_bce_dice_s01` set a new record low on short-event misses (`57/190` V1, `60/190` LONO) and cut LONO overlap FP `-12.1%` (`1,003 -> 882`), and primary `C_plus_dice_50_50_infer_wake` lifted V1 `+0.01005` (`0.74353`), but Soft-Dice increased overconfidence on both architectures (LONO $T$: TCN `1.737 -> 2.244`, U-Net `0.902 -> 1.252`) and degraded `1D U-Net` (`0.75300` vs `0.77421` LONO F1, AP `-0.03239`), so primary missed its LONO gate (`0.79372` vs `0.79443`, 4/0/6 nights). Dropped; ZERO submissions (live Kaggle & HubIA DGX SSH blocked).
- [x] 2026-12-20 01:40 CET: Test preregistered explicit causal past-15 s onset-contrast inputs (`enriched_v1 + past-15s delta`, 246 ch, exact Candidate C `BCE(pw=sqrt)`) for full-night neural training (`experiment/2026-12-20-onset-contrast-neural`, `e59afa4`, 52 fits on MPS): standalone 2-seed `TCN_onset15_s01` jumped `+0.02614` V1 (`0.75308`) and `+0.01984` LONO (`0.79414`, 7/10 nights, AP `0.88695`), primary `C_plus_onset15_50_50_infer_wake` reached `0.76347` V1 / `0.80195` LONO (AP `0.89346`, short misses `85 -> 69/190`), and diagnostic `C_replace_tcn_unet_onset15_infer_wake` reached `0.76954` V1 / `0.80575` LONO (7/10 nights); `UNet_onset15_s01` regressed LONO (`-0.00955` F1, AP `-0.02770`), causing primary to narrowly miss its strict per-night gate (`6/0/4` vs `>=7/10`, worst `-0.01672`). Exploratory lead; ZERO submissions (live Kaggle blocked).
- [x] 2026-12-24 02:02 CET: Test preregistered 5-seed TCN-only `enriched_onset15` swap and 5-seed multi-window `past-5s + past-15s` TCN ablation (`experiment/2026-12-24-tcn-onset-5seed`, `345128c`, 104 new fits on MPS + 26 verified Approach 38 `s0, s1` fits): standalone 5-seed `TCN_onset15_s04` beat `TCN_base_s04` by `+0.02051` LONO (`0.79347`, 8/10 nights, worst `-0.00915`, AP `0.89194`) and cut V1 short misses to `51/190`; primary `C_replace_tcn_onset15_5seed_infer_wake` reached `0.74877` V1 / `0.80002` LONO (short misses `85 -> 67/190`), and diagnostic `C_replace_tcn_both_onset_5seed_infer_wake` reached `0.76519` V1 / `0.80225` LONO (`7/10` nights), while primary missed its strict per-night gate (`6/0/4`, Night 3 `-0.03542`) due to fold-3 2-night calibration threshold drop (`0.4215 -> 0.2329`). Strong exploratory lead; ZERO submissions (live Kaggle blocked).
- [ ] Next modeling hypothesis: preregister **calibration threshold stabilization** (smoothed/bootstrap calibration-F1 curve or calibration-only temperature-scaled ensemble weighting on `GRU_C + TCN_onset15_s04 + UNet_C`) to eliminate fold-3 threshold jumps, AND test a **regularized/bottlenecked `1D U-Net`** (`246 -> 64` 1x1 input projection or dropout `0.25–0.30`) on `enriched_onset15` (plus `BiGRU` on `enriched_onset15` once HubIA DGX GPU access returns).
- [ ] Once live Kaggle access/quota is verified, prepare and evaluate a single final-fit submission (comparing `C_infer_wake_mask` vs the validated `TCN_onset15` upgrade).
