# Progress log

## 2026-11-14 — experiment campaign
- User requested independent subagents, cross-validation, precise parameter logs and project rules.
- Preserved existing raw data, first baseline and Kaggle result (public F1 0.16500).
- Created TODO.md, AGENTS.md, configs/cv.json and src/experiments/reports/logs/tests layout.
- Fixed evaluation protocol: three folds by whole night, separate calibration night for thresholds, at most 60,000 uniformly sampled fit seconds per fold. Validation uses every second and all ten labelled nights once.
- Explicit requested anomaly experiments: autoencoder and DBSCAN.

- Completed three reference, four supervised, four wavelet/context and four anomaly configurations (15 total; 12 trained variants).
- Aligned anomaly cutoff grid and >= convention to the shared evaluator, then reran all four; final log is reports/anomaly/run_aligned.log. Pre-alignment results retained for provenance.
- Winner: hgb_enriched_stage_context, pooled F1 0.5800728872997318 (rounded0.58007); foldF1 .576495/.634164/.556564.
- Independent audit passed prediction coverage, labels, pooled/fold/night metrics and representative raw feature/context calculations. Main limitations recorded explicitly.
- Fitted selected model on60k seconds from nights0–8, cutoff on night9; no refit. Wrote and checked145260-row submission. No new Kaggle upload.
- Updated original Word CV project entry to two concise bullets; rendered/inspected all3 pages, reopened saved original. Prior source backed up in task work directory. Only project title/bullets changed.

## Ongoing research and scheduled development
- Created and verified private GitHub repository Farfire/beacon-arousal-detection; initial main commitf7e048b.
- Added RULES.md and daily research workflow; independent idea branches, no automatic merges.
- Rechecked all15 array headers, every sample finite, all281520 CSV/NPY labels and145260 testIDs exactly match;12channels at250Hz. Zero training arousal seconds coincide with58,620 annotated wake seconds.
- Submitted contextual HGB model; Kaggle verified Success/publicF1 .60577, improving from .16500.
- Three new isolated branches running multiscale normalization/offline context, CatBoost and a temporal convolution model.

## 2026-11-15 continuation
- Verified and published multiscale502-feature HGB: localF1 .743295; publicKaggleF1 .74500, rank6 under user-updated teamnameFARFIRE. File145260 rows/SHA256checked;5slots available before submission.
- Finalized completed temporal12/40epoch results and longer autoencoder/DBSCAN experiments on their own branches, without merging code.
- Starting normalizedCatBoost and wavelet-plus-multiscale controlled extensions; no thresholds selected from leaderboardfeedback.
- Daily automation beacon-daily-research-and-submissions remains configured ACTIVE at00:00 local time; previous execution success is not inferred from configuration.

- Completed42 indexed configurations/reruns across originalprotocol and separateV2 budgetablation.
- CatBoost/HGB equal-weight ensemble improves every localfold (pooledF1 .747288) but publishedpublicscore .65459 is worse. Bestpublicscore .74500/rank6 remains intact. No further parameters tuned againstpublicscore.
- Using allfitnightseconds losesV2 comparison (.733524 versus rerun60kcontrol .743295); no final-testmodel or upload for that candidate.
- Addedwavelet, durationrules, deeperneural and extendedanomaly negative results, allsource/metadata on idea branches without merging.
- Nextpriority: predeclared multi-night innercalibration comparison with bothlocal/publicchampions rerun. No claimof0.81performance.

## 2026-11-16 — scheduled calibration robustness run
- No competing training process or active campaign found; original data/baselines and user-untracked files preserved. Private repository verified. User ONE/day submission maximum now persisted in AGENTS.md/RULES.md, overriding historical five/day text.
- Live Kaggle: best publicF1 .74500, latest .65459, FARFIRE rank7 (previous6), four successful historical uploads. Upload dialog did not expose remaining quota/reset; none inferred from Paris midnight. ZERO submissions this run.
- Preregistered separate cv_calibration_v3 protocol (original outer nights, first fitnight moved to second calibration, uniform60k, seed42+fold, twoCPUthreads). Reran RF72, contextualHGB, public-champion multiscaleHGB, depth6CatBoost, derived local-champion equalweightensemble, and three untrained references. Whole-night label-free offline normalization/futurecontext exception retained.
- Branch experiment/2026-11-16-calibration-v3 commit8480f35; plan6c33b94. 12 fitted foldmodels,23 resultconfigs including five explicitly posthoc common-grid diagnostics. All281520 seconds, pooled/fold/night metrics, source hashes and binary >= decisions audited; full scores/predictions kept ignored locally, no fitwarnings. Sources/license/accessdate in branch PLAN.md; corrected initial incomplete attempt retained in failures.json.
- HGB own-grid single .734219 -> pooledtwo .763057; matching candidategrid lifts single to .755399. Residual improvement onlyfold1 (nights1,4,7); otherfold cutoffs identical. CatBoost .758527->.763939 and ensemble .760223->.765591 show same concentration. Worst-nightensemble .768513 is descriptive, not promoted. RF and contextualHGB do not consistently benefit. V3 is exploratory and separate from V1; no public improvement claimed.
- Decision: ZERO submissions, no final competition refit/artifact: residual gains small/concentrated and alternative calibration pairs untested. Next: preregister alternative nightpairs with matched201 cutoff grids before filtering/longer-window experiments. No merge, external weights/data, paidcompute or CV changes.

## 2026-11-17 — alternate calibration pairs V4
- No active competing campaign/process found; original data/baselines and user-untracked files preserved. GitHub verified PRIVATE. Commis researched sources; second reviewed supplied threshold math (local reads unavailable); parent inspected code/state directly.
- Preregistered eebc359, branch experiment/2026-11-17-calibration-v4, final1904720. Reserve highest-index original fit night: pairs [8,7],[9,8],[9,7], original outer validation preserved, uniform60k, seed42+fold, two threads. Separate V4: changed fit composition forbids direct V1/V3 gain claims. Identical pooled201 grid and >= decision for original-night, pooled-two and minimum-night objectives; no validation-selected parameters. Existing offline label-free full-night normalization/future context retained.
- Completed12 fold fits across RF72/contextualHGB/multiscaleHGB/depth6CatBoost; derived equalweight local champion; three untrained references. 18 complete results, no fitwarnings. Audit recomputed281520seconds, all pooled/fold/night metrics, calibration-only cutoffs/curves, >= predictions, labels, coverage, protocol/source hashes. Full scores/predictions remain ignored locally. Sources/licenses/accessdate in PLAN.md; exact settings/defaults, sample hashes, versions/runtimes in aggregateJSON. No code merges, external data/weights or paidcompute.
- Matched single vs pooledtwo F1: RF .177996->.197341; contextual .540603->.570834; multiscale .742066->.740800; CatBoost .738008->.740361; ensemble .743934->.743999. Strong-family residual gains remain onlyfold1; HGB/night4 loses .069421 and night2 .056923. Ensemble/night4 loses .051101. Worst-night CatBoost .723923. No robust general benefit from second calibration night. FoldF1 rises slightly for HGB while pooledF1 falls; never substitute fold average.
- Live Kaggle: best .74500, latest .65459, FARFIRE rank7, four successful historical uploads. Remaining5, reset notice exactly "You have 5 submissions remaining today. This resets in a day." Strict userONE/day including manual remains in force. ZERO submissions, no final-testrefit/artifact; no auth/quota blocker. .81 remains unmeasured.
- Next: pause additional calibration pair searches; preregister longer spectral-window/bandpass ablation under unchangedV1 with both champions/reference controls. Seek new labelled nights for untouched evaluation.

## 2026-11-18 — longer spectral windows/filtering under unchangedV1
- No other active campaign/training found at start; PRIVATE repo verified. Preserved original data/baselines and user-untracked baseline/run.log + inspect_data.ipynb. Commis gathered primarydocs; second reviewed supplied math; parent verified sources/code/state.
- Preregistered773c4ed, implementationd968432, final75390648dbd59171251c384aaa2e3677e938ecbf; branchexperiment/2026-11-18-spectral-windows. Three fixed candidates add72 raw+72 normalized relative bandpowers to502 multiscale features: centered4s Hann PSD,8s Welch averaging three4s segments, fourth-order Butterworth.5–45Hz SOS forward/backward then4s PSD. Same configs/cv.json, seed42+fold, uniform60k, shared201calibration grid >=, two threads/experiment. Existing full-night label-free normalization/future-context exception explicit; no external data/weights.
-21 planned foldfits across7families,11 fixed results incl5controls and3 fixed.5 CatBoost blends. Additional3 identical CatBoost audit refits capture resolved defaults and exactly reproduce all scores; no fitwarnings or failed/unfinished fits. Controls RF .184048/contextualHGB .580073/publicHGB .743295/CatBoost .741658/localensemble .747288 exactly reproduce V1. All281520seconds, every fold/nightF1/precision/recall, calibration-only cutoffs, blends, source/protocol/sample hashes and30new featurefiles audited. Data audit passed all15nights/12channels/250Hz and145260sampleIDs. Full predictions/features remain ignored locally.
-Standalone4s .729424,8s .732910,bandpass4s .737579 all regress;8sblend .741174 and filteredblend .739922 regress.4sblend 0.754249201, +.006962 over localensemble; allfolds improve .004994/.008003/.005224 and8/10nights improve, but night8 -.066465 and night0 -.013422. Retain as unpromoted lead; calibration thirds descriptive only (not independent nights), cutoffs differ across folds. ZERO uploads, no final-testrefit/artifact, existing champions retained.
-Live run-start Kaggle best .74500/latest .65459/FARFIRE rank9/four successful submissions. Quota5: "You have 5 submissions remaining today. This resets in an hour." Do not infer reset; strictONE/Kaggleday including manual; refresh live before future upload. No auth/quota/resource blocker; .81 remains unmeasured.
-Next: seek new labelled nights before promotion; preregister short-window versus preceding30s spectral contrasts under V1 with frozen controls. Do not repeat absolute-window/filter ablation or tune night8-specific cutoffs. Branch pushed without merge; main only registry/aggregate/docs.

## 2026-11-20 — spectral change contrasts, unchanged V1
- No active competing campaign/process at start (app inventory/worktrees/processes); repository PRIVATE checked before/after. Original data/baselines and user-untracked files preserved. Primary method/license review plus external eligibility screen; no external data/weights download.
- Preregister3816d5a, implementation278084b, finalef20d18356f519d0a325a8253b26d5c53b418fcc; branchexperiment/2026-11-20-spectral-contrasts pushed without merge. Three fixed646feature variants add raw/normalized logpower contrast against previous30feature rows lagged4seconds, plus three fixed .5CatBoost blends. Same configs/cv.json, uniform60k, seeds42/43/44, twoCPUthreads, HGB200 and5s smoothing. Existing offline whole-night label-free normalization/futurecontext exception explicit; repeatedfirst edge effects in first34seconds.
- Nine new fold fits, six complete configs, no fitwarnings or unfinished fits. Five originalV1 controls plus prior4s blend reused as frozen outputs (not refits), reaudited against exact protocol/source/versions/predictions/calibration/sample hashes. All281520seconds, per-fold/per-night pooledF1/precision/recall and30featurefiles audited. All15nights/12channels/250Hz/labels/sampleIDs pass dataaudit. Full predictions/features remain ignored locally.
- Standalone contrast .746359223/rawcontrast .745994529/normalizedcontrast .745510126 all trail localchampion .747287679. Blends .755843670/.751039374/.734350133. Bestcontrastblend +.008555991 versus localchampion, +.001594469 versus prior4slead; foldchanges +.048184715/-.065693413/-.002185081. Six nights improve but night1 -.153771051/night7 -.092030686. No promotion, ZERO submissions, no final-test refit/artifact. Champions unchanged.
- LiveChrome runstart: bestpublic .74500/latest .65459/FARFIRE rank11/four historical successful uploads. Remaining5: exact notice 'You have 5 submissions remaining today. This resets in an hour.' No reset inferred; strictONE/Kaggleday includingmanual retained. No auth/quota/compute blocker; .81 unmeasured.
- External eligibility: PhysioNet2018 differs in200Hz/target margins/ignoredlabels; DOD-O/RobustSleepNet may overlap dodo competition cohort and solve30s sleepstaging. No valid independent arousal benchmark established; reject automatic weight/data download.
- Next: preregister spatial EEG agreement (channelmedian/spread) for isolated-channel artifact resistance under unchangedV1. Resolve subject-level provenance/exclusion/arousallabels before external transfer. No arbitrary cutoff/calibrationpair search.
- Registry hazard found by inspection: experiments/refresh_registry.py picks highestF1 and overwrites champion fields without promotion gates; do not invoke until fixed on an isolated branch. This run adds entries explicitly and asserts both champions remain unchanged.
