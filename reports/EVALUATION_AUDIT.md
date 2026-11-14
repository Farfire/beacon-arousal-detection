# Independent evaluation audit — 2026-11-14

## Outcome

**No target leakage, row-alignment error, or score-calculation error was found in the audited supervised/wavelet runs.** The reported scores are useful exploratory comparisons. They are not untouched final estimates of the system selected after this experiment campaign.

The audit examined `src/beacon/evaluation.py`, both supervised and wavelet experiment implementations, saved results and prediction files. It independently checked all four supervised runs, all four wavelet runs and three reference predictions. Executable evidence is in `reports/audit_checks.py` and `reports/EVALUATION_AUDIT_CHECKS.json`.

## Verified

- Fit, calibration and outer-validation recording sets are disjoint in every fold. Outer validation covers all ten labelled recordings exactly once.
- For all eleven audited prediction files, every one of 281,520 `(record, second)` keys occurs once; seconds follow original array order; targets exactly match the original label arrays; fold IDs match `configs/cv.json`.
- Pooled, fold and per-night F1, precision and recall independently recompute from saved predictions to within 1e-12. Pooled average precision also recomputes where saved. Pooled F1 is calculated from concatenated predictions, not an arithmetic mean of fold F1 scores.
- Every saved supervised/wavelet prediction equals `score >= threshold` for that fold. Static inspection confirms thresholds are chosen using calibration labels only. Models are trained on the fixed-seed uniform fit sample, without refitting on calibration or outer validation.
- Feature construction does not use arousal labels. Expert hypnograms are a supplied competition input for both training and test recordings.
- Direct comparisons with raw signals passed at eight boundary/interior seconds of each of ten nights: second 0, 1, 29, 30, 31, 1000, the midpoint and final second. Checks covered original 72 measurements, enriched 120 signal measurements, spectral current values and Haar feature current values.
- The cached enriched/current feature order is preserved in context arrays. Independent naive rolling means confirm that the preceding 30-second means exclude the current second, never cross night boundaries, and pad the beginning correctly. Hypnogram one-hot columns agree with expert stage start times.
- Wavelet context was checked similarly; Haar output values were recomputed from the raw windows. The source hash stored by every shared-harness experiment matches the current evaluation harness.

These are strong targeted checks, not a full independent reconstruction of every cached feature at every second or a complete retraining of every estimator.

## Interpretation concerns

1. **Selection optimism.** Choosing the winning feature/model family after seeing outer-fold results reuses the outer validation data for model selection. Nights 8 and 9 were also explored in the first baseline before this campaign. All ten nights must therefore be described as development data. An unbiased final estimate would require genuinely new labelled nights, an untouched final holdout fixed before further tuning, or an outer evaluation that includes the entire model-selection procedure. The hidden Kaggle score remains separate, but repeatedly selecting methods from public leaderboard feedback would also bias development.

2. **Only one calibration night per fold.** Calibration nights are 8, 9 and 9. Night 9's repetition is allowed because these are different folds, but it gives a narrow and sometimes unstable basis for transferring a cutoff to new nights. For example, the stage-enriched model without context selected an approximately 0.9897 cutoff in fold 0, producing very high precision and low recall. Do not attribute that fold's weakness solely to feature quality. Multiple inner calibration nights or inner grouped cross-validation could improve cutoff stability.

3. **Recording-separated does not establish patient-separated.** The available metadata identifies recordings, not a verified patient identity key. The implementation demonstrates separation by night; it should not claim separation by patient unless independent metadata establishes that each night belongs to a different person.

4. **Model comparison is not a pure feature ablation across every family.** The enriched supervised models use 150 boosting iterations, learning rate 0.1 and regularisation 1; the wavelet family uses 120, 0.08 and 2 respectively. Within each family the comparisons are better controlled. Cross-family differences reflect the entire recipe, not only wavelets versus other features. Anomaly detectors additionally use normal-only fit samples with smaller caps by design.

5. **Centered smoothing uses future signal context.** The five-second smoothing candidate uses two seconds after the predicted second, independently within each night. This is appropriate for offline full-night competition predictions. It must not be described as a strictly real-time/causal detector. The width is a fixed candidate, but choosing the smoothed candidate from outer-fold results still belongs to model selection.

6. **Pooled average precision mixes score scales.** Scores from separate models/folds need not be comparably calibrated. The pooled F1 uses each fold's own calibration cutoff and is well defined; pooled average precision should be treated descriptively. Prefer per-fold ranking scores when interpreting ranking quality.

7. **Initial and Kaggle scores use other data.** The first 0.205 validation result selected its threshold on those same two nights. The 0.16500 public Kaggle score is measured on hidden test data. Neither supports a direct numerical claim that the new cross-validation score is an equivalent improvement on the leaderboard.

8. **Cache provenance is lightweight.** Cached filenames encode feature versions, but the loaders do not automatically invalidate caches when feature implementation or source data changes. Current spot checks passed. Future feature changes should bump versions or record source/data hashes in cache metadata to avoid stale-cache experiments.

## Anomaly protocol alignment

The first anomaly runs used a slightly different cutoff convention (201 quantiles ending at 0.999 and strict `>`). The parent requested alignment; all four variants were rerun using the same 201 quantiles from 0 to 1 and `>=` as the shared harness. Current result files and `run_aligned.log` are the aligned results; `summary_pre_alignment.json` preserves the superseded comparison. Normal-only training sample caps remain intentionally smaller and are documented.

## Recommendation

Use pooled cross-validated F1 to pick a **development candidate**, retain fold/night results and the honest exploratory label, and reserve further independent evaluation before making claims about generalisation. No blocking implementation defect was identified in the audited experiments.
