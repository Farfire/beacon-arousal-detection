# Fixed minimum-duration postprocessing

Outcome: neither preregistered operator improves the unchanged smooth5 champion. No final model or submission was trained; no Kaggle upload.

All values below are exploratory development scores, not untouched test estimates. Same configs/cv.json, all 281,520 validation seconds, whole-night splits, seeds42/43/44, uniform60k fit seconds, full calibration nights and201 quantiles with >= decisions. Features are exactly experiments/multiscale.py feature_fn("combined"),502 columns; unchanged HGB builder and5-second nearest-edge smoothing. Every predict_proba receives exactly one entire night. The two operators were fixed before observing results; no size/threshold tuning outside calibration.

Reference pooled F1: 0.7432950191570882.

## hgb_smooth5_opening3
Pooled: {"f1": 0.7418207185211022, "precision": 0.8261342448725917, "recall": 0.673123180149386, "seconds": 281520, "positive_seconds": 7899, "predicted_positive_seconds": 6436, "average_precision": 0.8419986657516451}
Folds: [{"fold": 0, "f1": 0.7179637214745466, "precision": 0.8444597384721266, "recall": 0.6244274809160305, "threshold": 0.5781201368376967, "calibration_f1": 0.8390879478827361, "fit_sample_seconds": 60000}, {"fold": 1, "f1": 0.7574059247397918, "precision": 0.7531847133757962, "recall": 0.7616747181964574, "threshold": 0.563718394089425, "calibration_f1": 0.8006644518272426, "fit_sample_seconds": 60000}, {"fold": 2, "f1": 0.7666466706658668, "precision": 0.8430079155672823, "recall": 0.7029702970297029, "threshold": 0.538609997107038, "calibration_f1": 0.7973421926910299, "fit_sample_seconds": 60000}]
Runtime seconds: 58.99. Exact versions, settings, protocol, per-night metrics and source hashes are in the paired JSON.

## hgb_smooth5_closing_opening3
Pooled: {"f1": 0.742359902540898, "precision": 0.8246210949582431, "recall": 0.675022154703127, "seconds": 281520, "positive_seconds": 7899, "predicted_positive_seconds": 6466, "average_precision": 0.8416701960601638}
Folds: [{"fold": 0, "f1": 0.7190323520839406, "precision": 0.8414051841746248, "recall": 0.627735368956743, "threshold": 0.5781201368376967, "calibration_f1": 0.8390879478827361, "fit_sample_seconds": 60000}, {"fold": 1, "f1": 0.7586206896551724, "precision": 0.755591054313099, "recall": 0.7616747181964574, "threshold": 0.5663189737188705, "calibration_f1": 0.8039867109634552, "fit_sample_seconds": 60000}, {"fold": 2, "f1": 0.7662208025554003, "precision": 0.8409290096406661, "recall": 0.7037037037037037, "threshold": 0.538609997107038, "calibration_f1": 0.7973421926910299, "fit_sample_seconds": 60000}]
Runtime seconds: 16.84. Exact versions, settings, protocol, per-night metrics and source hashes are in the paired JSON.

## Interpretation and checks
Opening is size3 minimum filtering followed by size3 maximum filtering. Closing reverses that order; closing then opening fills interior gaps of1–2 seconds before removing interior positive runs of1–2 seconds. The grayscale operators commute exactly with >= thresholding: min(s)>=t iff every sample>=t, max(s)>=t iff any sample>=t. Thus these are threshold-independent versions of binary duration rules.912 checks covering6 thresholds, synthetic event/gap lengths and random scores passed, including equality cases. Interior event lengths1–7 independently checked.

Nearest-edge extension can preserve edge-touching runs shorter than3 seconds. No zero-padding or special boundary fix was added. This is an offline method: opening adds up to2 seconds of future-score dependency; closing then opening up to4, beyond the unchanged5-second smoothing and full-night feature context. Full-night label-free median/IQR normalization remains unchanged. No labels enter inference feature construction.

Hypothesis provenance: parent campaign verified all868 contiguous training-label events have duration at least3 seconds; this was supplied before these operators were evaluated. This script does not repeat that dataset scan. It does not prove the annotation rule generalizes to unseen recordings.

All per-second predictions remain local in ignored *_predictions.csv files. run.log records completed folds; no convergence warnings or failed fits were emitted. A fitted HGB is reused only within the same process for the same seed, identical feature matrix and sampled fit targets; operators have no fitted parameters.

Primary sources accessed2026-11-15:
- https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.grey_opening.html (erosion then dilation; small-object removal).
- https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.grey_closing.html (dilation then erosion; small-hole filling).

Next step: retain champion; duration cleanup alone does not improve this fixed comparison.
