# Mastoid-referenced EEG pooling results — 2026-11-22

Nine new HGB fold fits, three feature variants and three fixed equalweight CatBoost blends. Six frozen reference configurations audited again, not refitted. Unchanged V1 whole-night protocol, uniform60k, seeds42/43/44, two CPU threads. All scores are exploratory development measurements on reused nights, not untouched test estimates.

No promotion; ZERO submissions, no final competition refit/artifact. Best fixed mastoid/CatBoost blend pooled F1 .750189198, +.002901520 over local champion: all three fold gains +.004288922/+.002714791/+.000918812 and8of10 nights improve, but night1 -.004881912/night8 -.002434740. Gain remains small and below prior unpromoted4s blend .754249201 and contrast blend .755843670. Normalized standalone .748467947/context .749262941 each regress on fold2; raw .725401189, rawblend .730115655 and contextblend .738631203 have large fold1 losses. Montage restriction improves the previously weak normalized blend .730632552 to .750189198 but does not establish robust champion improvement. Calibration thirds show substantial cutoff variability and are descriptive, not independent nights. Champions unchanged; no settings/cutoffs tuned after validation.

Reference ensemble_control: pooled F1 0.747287679.
Reference hgb_control: pooled F1 0.743295019.
Reference welch4_blend: pooled F1 0.754249201.

## mastoid_blend
Pooled F1 0.750189198; precision 0.821579265; recall 0.690213951; change versus local champion +0.002901520.
Prior all-eight F1 0.730632552; change +0.019556647.
Fold F1: [0.7289182588708519, 0.7614173228346457, 0.7739372268573699]. Fold changes: [0.0042889224666486925, 0.002714791189076027, 0.0009188121255844228].
Calibration-only cutoffs: [0.6117202668876341, 0.577344810845578, 0.5577655304195883]. Per-night F1 changes: {'0': 0.005091466924936894, '1': -0.00488191244239633, '2': 0.0026793962076041566, '3': 0.00906258850184083, '4': 0.006758143018521845, '5': 0.0027253286921795628, '6': 0.0019127074903163566, '7': 0.0036846194740931537, '8': -0.0024347399062132347, '9': 0.0017728750123116033}. Runtime: 1.17s.

## mastoid_context
Pooled F1 0.749262941; precision 0.817230033; recall 0.691733131; change versus local champion +0.001975263.
Prior all-eight F1 0.749845838; change -0.000582896.
Fold F1: [0.7296557683998272, 0.7602020987174505, 0.7705661866245808]. Fold changes: [0.0050264319956239145, 0.001499567071880814, -0.0024522281072046903].
Calibration-only cutoffs: [0.5701011271273384, 0.534855600330939, 0.5362332620260063]. Per-night F1 changes: {'0': -0.002720256268793353, '1': -0.0037902923538231104, '2': 0.0053054186818494165, '3': 0.00960903658927259, '4': 0.0036539532293986543, '5': -0.004396682088367854, '6': 0.01060014504415896, '7': -0.0004000400040004015, '8': -0.006926107656450742, '9': 0.01721975689754973}. Runtime: 66.95s.

## mastoid
Pooled F1 0.748467947; precision 0.820501208; recall 0.688061780; change versus local champion +0.001180269.
Prior all-eight F1 0.747386639; change +0.001081308.
Fold F1: [0.7266918385129247, 0.7628626692456479, 0.7707838479809976]. Fold changes: [0.002062502108721498, 0.004160137600078273, -0.002234566750787814].
Calibration-only cutoffs: [0.580645649888549, 0.5478963901950504, 0.5472252837499406]. Per-night F1 changes: {'0': -0.00436167457579717, '1': -0.023165560471976376, '2': 0.0094399638818774, '3': -0.005061705283469831, '4': 0.02089473980805656, '5': -0.004904254805776942, '6': 0.012446204415957896, '7': 0.005449282403190314, '8': -0.012173190052335192, '9': 0.008765882005318582}. Runtime: 55.02s.

## mastoid_context_blend
Pooled F1 0.738631203; precision 0.757450772; recall 0.720724142; change versus local champion -0.008656475.
Prior all-eight F1 0.732496441; change +0.006134762.
Fold F1: [0.7346590909090909, 0.6865761689291101, 0.7782608695652173]. Fold changes: [0.010029754504887634, -0.07212636271645956, 0.0052424548334318866].
Calibration-only cutoffs: [0.5998965416954138, 0.322090832765356, 0.544081637900409]. Per-night F1 changes: {'0': 0.010776628502552454, '1': -0.16160612128146445, '2': 0.00717635573591624, '3': 0.015063679609314984, '4': 0.0221013698282595, '5': 0.007147934572865666, '6': 0.004321521175453702, '7': -0.09577957795779568, '8': 0.0018862036208250332, '9': 0.021960234822312907}. Runtime: 1.10s.

## mastoid_raw_blend
Pooled F1 0.730115655; precision 0.745579309; recall 0.715280415; change versus local champion -0.017172023.
Prior all-eight F1 0.730126030; change -0.000010375.
Fold F1: [0.7274551971326165, 0.6672428694900605, 0.7771814748558935]. Fold changes: [0.0028258607284132875, -0.09145966215550916, 0.004163060124108053].
Calibration-only cutoffs: [0.6126577210508857, 0.3017603511515324, 0.5496871775525367]. Per-night F1 changes: {'0': -0.0010720106025989828, '1': -0.19245360262008726, '2': 0.0030511556276083818, '3': 0.006254388558004864, '4': 0.006968347168792577, '5': 0.0066352014545113525, '6': 0.004251962444205004, '7': -0.10927084611295135, '8': 0.00289957009952857, '9': 0.010465571205007795}. Runtime: 1.09s.

## mastoid_raw
Pooled F1 0.725401189; precision 0.732756394; recall 0.718192176; change versus local champion -0.021886490.
Prior all-eight F1 0.745359291; change -0.019958102.
Fold F1: [0.726745870762098, 0.6472707121086173, 0.7785575048732943]. Fold changes: [0.002116534357894717, -0.11143181953695236, 0.0055390901415088845].
Calibration-only cutoffs: [0.5849366961865593, 0.26264377525911936, 0.5122366292691761]. Per-night F1 changes: {'0': -0.005789629143100883, '1': -0.22612757731958766, '2': 0.01747233253371505, '3': -0.013709970564484197, '4': -0.0006742062121883885, '5': 0.009469837811985626, '6': 0.0190124443318358, '7': -0.13162612035851473, '8': -0.011227754244514054, '9': 0.0061343671786818765}. Runtime: 55.93s.

F1 balances false alarms and missed arousal seconds. Precision is the fraction of predicted arousal seconds that are correct; recall is the fraction of true arousal seconds detected. Pooled metrics are recomputed from all281520 decisions, never the mean fold F1. Every night precision/recall and calibration-third diagnostic is in the result JSON. Thirds are descriptive, not independent calibration nights.

## Implementation and audit

Median and linear q75-q25 of ten measurements across five mastoid-referenced EEG derivations [0,1,3,6,7]; original502 features retained. Append20 normalized summaries,40 normalized/raw summaries or180 normalized summaries plus exclusive past/future5/30 means and both differences. Full-night label-free normalization and future context are existing offline exceptions. Five correlated derivations use two mastoid references, not a single common reference; no independence claim. Original all-channel502features remain. No artifact rejection or night-specific tuning. Exact settings, defaults, versions, seeds, counts, splits, source/protocol/sample hashes, warnings and runtimes are in JSON. Full features/probabilities/predictions stay locally ignored.

[PLAN.md](PLAN.md) contains sources, licenses, hypothesis and preregistered boundaries. [audit.json](audit.json) verifies coverage/labels, pooled/fold/night metrics, probability decisions, shared calibration201grid/>= firstmax, feature integrity, frozen defaults and controls. No external data/weights downloaded. No failed or unfinished model fits.

Live Chrome check2026-11-22 run-start: best publicF1 .74500, latest.65459, FARFIRE rank11, four successful uploads. Quota5: You have 5 submissions remaining today. This resets in an hour. StrictONE per Kaggle day including manual; refresh history/quota/reset before any future upload. Target.81 remains unmeasured.

Reproduce with retained local ignored artifacts: mastoid_pooling_audit.py --frozen, mastoid_pooling.py, mastoid_pooling_audit.py, mastoid_pooling_report.py, using project Python. Frozen source and cache origin spectral-windows7539064; fresh machines must reconstruct prior pipeline first.

## Next hypothesis

Pause further channel-pooling variants. Audit explicit30–45Hz spectral slope validity (signal bandwidth/bins, no-power handling, reference effects and EMG contamination), then preregister a bounded unchangedV1 ablation if compatible. This is proposed, not tested; source/method/license review remains needed as NEXT_HYPOTHESIS.md records. Independent labelled arousal-night provenance remains a priority; no external downloads before compatibility gate. Registry fix57033d7 remains unmerged; avoid main refresh_registry.py.

Registry maintenance: separate branch experiment/2026-11-21-registry-preservation a593b56 preserves champion snapshots and prior decision metadata, tested against a higher unpromoted candidate and new protocol. Main executable is intentionally unmerged and must not be run until the fix is integrated. No automatic merges.
