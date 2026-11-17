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
