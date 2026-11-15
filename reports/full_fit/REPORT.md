# V2 controlled training-budget ablation

Outcome: all-fit pooled F1 0.733524355301 versus rerun60k control 0.743295019157; difference -0.009770663856. Keep the existing60k champion. Full-fit did not qualify for a final-test fit; no test artifact or Kaggle upload was generated.

V2 is a separate data-budget comparison. Its all-fit result must not enter the historical V1 fixed60k scoreboard. The V2 control reproduces prior V1 champion exactly. Scores are exploratory development scores on reused nights, not untouched test or Kaggle performance.

## control60k

502 unchanged features; pooled F1 0.743295019157; precision 0.826363073110; recall 0.675401949614; average precision 0.841043933527; runtime 61.33 seconds.

- Fold 0: fit 60000/148290 available seconds; F1 0.723094822571; precision 0.843856076035; recall 0.632569974555; cutoff 0.584818311741; calibration F1 0.835179153094.
- Fold 1: fit 60000/171420 available seconds; F1 0.755378486056; precision 0.747634069401; recall 0.763285024155; cutoff 0.574881645270; calibration F1 0.797342192691.
- Fold 2: fit 60000/160710 available seconds; F1 0.765143892131; precision 0.847903657449; recall 0.697103043638; cutoff 0.562073128349; calibration F1 0.797342192691.

Warnings: none.

## all_fit_seconds

502 unchanged features; pooled F1 0.733524355301; precision 0.694002033209; recall 0.777819977212; average precision 0.838338862863; runtime 109.32 seconds.

- Fold 0: fit 148290/148290 available seconds; F1 0.725972776021; precision 0.789709841460; recall 0.671755725191; cutoff 0.626292604654; calibration F1 0.822149837134.
- Fold 1: fit 171420/171420 available seconds; F1 0.674955595027; precision 0.533707865169; recall 0.917874396135; cutoff 0.387981336099; calibration F1 0.830601092896.
- Fold 2: fit 160710/160710 available seconds; F1 0.774954925422; precision 0.700652045050; recall 0.866886688669; cutoff 0.375869530012; calibration F1 0.803278688525.

Warnings: none.

## Rerun untrained references

- all_negative: pooled F1 0.000000000000.
- all_positive: pooled F1 0.054585220735.
- random_prevalence: pooled F1 0.028352919231.

## Interpretation

All-fit modestly improves folds0 and2 but loses substantially on fold1 because its calibration-selected threshold transfers poorly: precision drops while recall rises. Holding features, model parameters, smoothing, calibration procedure, nights and seeds fixed, using every available fitting second did not improve pooled F1. This does not establish that less data is generally better; it identifies a failure of this particular fixed pipeline and calibration setup. No further variants were run.

## Verification and provenance

audit.json independently recomputes pooled/fold/per-night metrics and checks exact281520 validation-second coverage, original labels, fixed night membership, >= decisions and expected fitting counts. All-negative/all-positive/random-prevalence references are audited too. Full predictions remain local and excluded from Git. Each result JSON includes exact settings, versions, source hash, configuration, timing, thresholds and every night metric. manifest.json hashes the V2 configuration and relevant source files.

Shared evaluator and original V1 config were not edited. Only process-local CONFIG was overridden. Offline label-free full-night median/IQR normalization, future signal context and centered5-second smoothing are unchanged. No external data or new dependencies. See PLAN.md and configs/cv_fullfit_v2.json for the frozen comparison.
