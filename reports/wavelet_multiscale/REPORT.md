# Wavelet additions to multiscale champion

Outcome: none of the three bounded candidates beats reference pooled F1 0.7432950191570882. Keep the existing champion. No final-test fit or submission was generated.

These are exploratory development scores from reused whole-night splits, not untouched test performance or Kaggle scores. F1 is the harmonic mean of precision and recall.

## hgb_haar_compact_smooth5

Features 574; elapsed 66.57 seconds; pooled F1 0.726576196351; precision 0.745801119701; recall 0.708317508545; average precision 0.845690160312.

- Fold 0: F1 0.725561187545; cutoff 0.589777961912; calibration F1 0.840390879479; 60000 fit seconds.
- Fold 1: F1 0.662601626016; cutoff 0.296238970932; calibration F1 0.789617486339; 60000 fit seconds.
- Fold 2: F1 0.771575613618; cutoff 0.543526703291; calibration F1 0.794019933555; 60000 fit seconds.

Warnings: none.

## hgb_haar_context_smooth5

Features 718; elapsed 82.65 seconds; pooled F1 0.727933673469; precision 0.733453283640; recall 0.722496518547; average precision 0.843708049397.

- Fold 0: F1 0.727770572129; cutoff 0.570859784799; calibration F1 0.837785016287; 60000 fit seconds.
- Fold 1: F1 0.639222412807; cutoff 0.261897617115; calibration F1 0.806010928962; 60000 fit seconds.
- Fold 2: F1 0.787335494946; cutoff 0.493129763153; calibration F1 0.803986710963; 60000 fit seconds.

Warnings: none.

## hgb_haar_spectral_smooth5

Features 637; elapsed 74.55 seconds; pooled F1 0.722241971798; precision 0.678806103130; recall 0.771616660337; average precision 0.844018368674.

- Fold 0: F1 0.727532504644; cutoff 0.577947810923; calibration F1 0.840390879479; 60000 fit seconds.
- Fold 1: F1 0.663981588032; cutoff 0.268072333275; calibration F1 0.816939890710; 60000 fit seconds.
- Fold 2: F1 0.748086834296; cutoff 0.241076083245; calibration F1 0.784153005464; 60000 fit seconds.

Warnings: none.

## Interpretation

Each addition slightly improves fold0 but loses substantially on fold1, where calibration on night9 selects much lower cutoffs than the reference. The spectral candidate improves fold1 ranking (average precision 0.863224 vs reference0.843935), but precision at the fixed calibration-selected cutoff drops. This supports neither replacing the champion nor tuning cutoffs on validation. Calibration transfer is the main observed weakness.

Possible next research: independently preregister a more robust calibration protocol and rerun reference plus candidates under that new protocol. Do not mix such results into this fixed comparison.

## Audit and provenance

audit.json verifies all281520 labeled seconds, exactly once over10 validation nights, exact per-night labels and second indices, frozen fit/calibration/validation memberships, binary >= decisions, and recomputed pooled/fold/per-night metrics. Full predictions remain local in this directory, excluded from Git. manifest.json records exact model defaults and source/protocol hashes. Full per-night metrics and thresholds are in each result JSON. run.log contains bounded-run progress.

See PLAN.md for exact feature definitions and preregistered settings. All candidates use offline full-night label-free normalization and future context, so no real-time claim is made. Existing source cache was reused; no external model/data or dependency was introduced.
