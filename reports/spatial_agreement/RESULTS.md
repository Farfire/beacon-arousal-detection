# Spatial EEG agreement results — 2026-11-21

Nine new HGB fold fits, three feature variants and three fixed equalweight CatBoost blends. Six frozen reference configurations audited again, not refitted. Unchanged V1 whole-night protocol, uniform60k, seeds42/43/44, two CPU threads. All scores are exploratory development measurements on reused nights, not untouched test estimates.

No promotion; ZERO submissions, no final competition refit/artifact. Best spatial_context pooled F1 .749845838 is only +.002558159 versus local champion and below prior unpromoted4s blend .754249201 and contrast blend .755843670. Fold changes +.009423939/-.000430831/-.005846598; night1 -.018110 and night8 -.020120. Seven nights improve but two folds regress. All three fixed CatBoost blends lose pooled F1, with fold1 losses .084-.091. No robust improvement; original champions unchanged. No parameters/cutoffs adjusted after validation.

Reference ensemble_control: pooled F1 0.747287679.
Reference hgb_control: pooled F1 0.743295019.
Reference welch4_blend: pooled F1 0.754249201.

## spatial_context
Pooled F1 0.749845838; precision 0.817204301; recall 0.692745917; change versus local champion +0.002558159.
Fold F1: [0.734053275737941, 0.7582717010509926, 0.767171816571541]. Fold changes: [0.009423939333737752, -0.0004308305945770474, -0.005846598160244465].
Calibration-only cutoffs: [0.5755097233874048, 0.545524561493291, 0.5053376001137176]. Per-night F1 changes: {'0': 0.0021723560452061585, '1': -0.018109939759036076, '2': 0.0019307645416921648, '3': 0.008508878645805407, '4': 0.009828070227191121, '5': -0.0009598749930241901, '6': 0.021092749768904073, '7': 0.0006188006188007078, '8': -0.020119828353979408, '9': 0.00482547458665028}. Runtime: 67.77s.

## spatial
Pooled F1 0.747386639; precision 0.824625726; recall 0.683377643; change versus local champion +0.000098960.
Fold F1: [0.7243934330960337, 0.764612954186414, 0.7701789264413519]. Fold changes: [-0.00023590330816958271, 0.0059104225408442845, -0.002839488290433567].
Calibration-only cutoffs: [0.5911239549798392, 0.5680335252030988, 0.5416466363186317]. Per-night F1 changes: {'0': -0.002307746789221854, '1': -0.0025707186544342564, '2': -0.0014820566664172086, '3': -0.005689184547804538, '4': 0.008190243551979282, '5': 0.0007601757264201758, '6': 0.0019599852515961302, '7': 0.00921575303597777, '8': -0.008245940736384738, '9': 0.013937793427230005}. Runtime: 54.40s.

## spatial_raw
Pooled F1 0.745359291; precision 0.761967733; recall 0.729459425; change versus local champion -0.001928388.
Fold F1: [0.7183590340413151, 0.7597633136094675, 0.7699933906146729]. Fold changes: [-0.006270302362888169, 0.0010607819638978055, -0.0030250241171125847].
Calibration-only cutoffs: [0.598819959845006, 0.5556558331784616, 0.2952141109770798]. Per-night F1 changes: {'0': -0.007239098192775795, '1': 0.0007559707241910907, '2': 0.057864937731357924, '3': -0.04181460448061525, '4': -0.0071742070414817505, '5': 0.008950589737659498, '6': 0.010403662089055299, '7': 0.005797979797979802, '8': -0.07801914549854605, '9': -0.0013808340237503325}. Runtime: 57.79s.

## spatial_context_blend
Pooled F1 0.732496441; precision 0.749172733; recall 0.716546398; change versus local champion -0.014791238.
Fold F1: [0.7318467695826186, 0.6748826291079812, 0.7722772277227723]. Fold changes: [0.007217433178415389, -0.08381990253758842, -0.0007411870090131556].
Calibration-only cutoffs: [0.605457026567663, 0.3133844868361219, 0.5323192318629908]. Per-night F1 changes: {'0': 0.0039048418604784585, '1': -0.17444234006734005, '2': 0.0015513646227197642, '3': 0.015138258206342403, '4': 0.010544481179709186, '5': 0.0031149782901117584, '6': 0.008230652150730489, '7': -0.10580006739485981, '8': -0.007280223691478849, '9': 0.0061343671786818765}. Runtime: 1.04s.

## spatial_blend
Pooled F1 0.730632552; precision 0.746107152; recall 0.715786808; change versus local champion -0.016655127.
Fold F1: [0.72810663609001, 0.6682148040638607, 0.7766567754698318]. Fold changes: [0.0034772996858067895, -0.09048772758170898, 0.0036383607380463534].
Calibration-only cutoffs: [0.614491378361076, 0.312533600737312, 0.546972961574831]. Per-night F1 changes: {'0': 0.0018869867694363274, '1': -0.1817667869034406, '2': 0.0038131249217050467, '3': 0.011303484860384239, '4': 0.0018122231913758613, '5': 0.008877096546075047, '6': 0.0008273049099584151, '7': -0.10905474599534803, '8': -0.0012887443055040748, '9': 0.007447828331244022}. Runtime: 1.08s.

## spatial_raw_blend
Pooled F1 0.730126030; precision 0.700174317; recall 0.762754779; change versus local champion -0.017161649.
Fold F1: [0.7234408602150537, 0.6672453703703703, 0.773588012514408]. Fold changes: [-0.0011884761891495232, -0.09145716127519932, 0.0005695977826225551].
Calibration-only cutoffs: [0.6190256607467658, 0.30449810011951534, 0.3077726475048113]. Per-night F1 changes: {'0': -0.001869637245508815, '1': -0.18249029933481153, '2': 0.060363418342309294, '3': -0.012552883625576605, '4': 0.005286771688590153, '5': 0.016832264910981998, '6': 0.004236040536818364, '7': -0.11545543934924463, '8': -0.07690321175053128, '9': 0.0026377345344149594}. Runtime: 1.08s.

F1 balances false alarms and missed arousal seconds. Precision is the fraction of predicted arousal seconds that are correct; recall is the fraction of true arousal seconds detected. Pooled metrics are recomputed from all281520 decisions, never the mean fold F1. Every night precision/recall and calibration-third diagnostic is in the result JSON. Thirds are descriptive, not independent calibration nights.

## Implementation and audit

Median and linear q75-q25 of ten measurements across all eight EEG derivations; original502 features retained. Append20 normalized summaries,40 normalized/raw summaries or180 normalized summaries plus exclusive past/future5/30 means and both differences. Full-night label-free normalization and future context are existing offline exceptions. Channels are correlated derivations, not eight independent sensors. No artifact rejection or night-specific tuning. Exact settings, defaults, versions, seeds, counts, splits, source/protocol/sample hashes, warnings and runtimes are in JSON. Full features/probabilities/predictions stay locally ignored.

[PLAN.md](PLAN.md) contains sources, licenses, hypothesis and preregistered boundaries. [audit.json](audit.json) verifies coverage/labels, pooled/fold/night metrics, probability decisions, shared calibration201grid/>= firstmax, feature integrity, frozen defaults and controls. No external data/weights downloaded. No failed or unfinished model fits.

Live Chrome check2026-11-20 evening: best publicF1 .74500, latest.65459, FARFIRE rank11, four successful uploads. Quota5: You have 5 submissions remaining today. This resets in an hour. StrictONE per Kaggle day including manual; refresh history/quota/reset before any future upload. Target.81 remains unmeasured.

Reproduce with retained local ignored artifacts: spatial_agreement_audit.py --frozen, spatial_agreement.py, spatial_agreement_audit.py, spatial_agreement_report.py, using project Python. Frozen source and cache origin spectral-windows7539064; fresh machines must reconstruct prior pipeline first.

## Next hypothesis

Preregister montage-aware spatial pooling: compare only the five supplied mastoid-referenced EEG derivations [0,1,3,6,7] rather than mixing these with F3_F4/F3_O1/F4_O2. Different references may make all-eight summaries inconsistent; this is an untested hypothesis, not grounds for promotion. Keep unchangedV1 and frozen controls. Prioritize independent labelled arousal-night provenance before external download; no arbitrary cutoff/calibration-pair searches.

Registry maintenance: separate branch experiment/2026-11-21-registry-preservation a593b56 preserves champion snapshots and prior decision metadata, tested against a higher unpromoted candidate and new protocol. Main executable is intentionally unmerged and must not be run until the fix is integrated. No automatic merges.
