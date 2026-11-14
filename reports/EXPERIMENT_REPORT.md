# Beacon experiment report

Completed 15 configurations: 12 trained variants plus three trivial references. Best pooled F1: **0.58007**.

F1 balances false alarms and missed arousal seconds. Pooled F1 is computed across all saved validation predictions; it is not the average of the three fold scores.

## Evaluation

Three fixed folds keep complete nights separate. Each fit uses at most 60,000 uniformly sampled seconds; all calibration and validation seconds are retained. Thresholds are chosen only on a separate calibration night. Every one of the 281,520 labelled seconds across ten nights is validated once. Autoencoders use at most 20,000 normal seconds; DBSCAN uses 6,000 normal seconds. Seeds are 42, 43 and 44.

## Results

- **hgb_enriched_stage_context**: F1 0.58007; precision 0.63486; recall 0.53399. Fold F1: 0.576, 0.634, 0.557.
- **hgb_combined_smooth5_context**: F1 0.54270; precision 0.45450; recall 0.67338. Fold F1: 0.612, 0.638, 0.464.
- **hgb_combined_context**: F1 0.52529; precision 0.59851; recall 0.46803. Fold F1: 0.508, 0.581, 0.515.
- **hgb_wavelet_context**: F1 0.44571; precision 0.58255; recall 0.36093. Fold F1: 0.367, 0.542, 0.478.
- **hgb_enriched_stage**: F1 0.36369; precision 0.41981; recall 0.32080. Fold F1: 0.201, 0.465, 0.422.
- **hgb_spectral_context**: F1 0.28178; precision 0.20311; recall 0.45993. Fold F1: 0.342, 0.452, 0.229.
- **hgb72**: F1 0.21285; precision 0.22049; recall 0.20572. Fold F1: 0.248, 0.255, 0.147.
- **rf72**: F1 0.18405; precision 0.21231; recall 0.16243. Fold F1: 0.196, 0.209, 0.164.
- **autoencoder_context8**: F1 0.15869; precision 0.10885; recall 0.29270. Fold F1: 0.173, 0.148, 0.138.
- **autoencoder_8**: F1 0.13840; precision 0.08956; recall 0.30434. Fold F1: 0.183, 0.109, 0.128.
- **dbscan_pca8**: F1 0.11841; precision 0.07713; recall 0.25472. Fold F1: 0.123, 0.097, 0.123.
- **autoencoder_3**: F1 0.11626; precision 0.06953; recall 0.35448. Fold F1: 0.159, 0.074, 0.121.
- **all_positive**: F1 0.05459; precision 0.02806; recall 1.00000. Fold F1: 0.074, 0.029, 0.056.
- **random_prevalence**: F1 0.02835; precision 0.02786; recall 0.02886. Fold F1: 0.034, 0.017, 0.031.
- **all_negative**: F1 0.00000; precision 0.00000; recall 0.00000. Fold F1: 0.000, 0.000, 0.000.

Precision is the fraction of detected seconds that are truly arousal. Recall is the fraction of true arousal seconds detected.

## What changed

- The strongest result uses 366 inputs: log amplitude and relative frequency-band power per channel, expert sleep-stage flags, and the preceding 30-second averages and differences. Gradient boosting combines small decision trees sequentially. Adding context improves the same enriched model from F1 0.36369 to 0.58007.
- Haar wavelets measure signal energy at different time scales. Combining wavelets with spectrum and a fixed five-second probability average reaches F1 0.54270. This offline smoother uses two future seconds.
- Autoencoders reconstruct normal training features and flag reconstruction errors. DBSCAN clusters normal training features after fit-only scaling and dimensionality reduction; unseen seconds are scored by distance to a fitted core point. These detectors trail supervised models here. They use normal training labels, so they are semi-supervised rather than fully unsupervised.

## Limits and checks

- These are exploratory development scores: the winner was selected after comparing these folds; nights 8 and 9 were explored before this campaign. They are not an untouched final performance estimate.
- One calibration night per fold can cause unstable cutoffs. Recording-separated evaluation does not prove patient-separated evaluation because no independent patient mapping was supplied.
- The autoencoders reached the 35-iteration limit without convergence; this bounded experiment does not establish their best achievable performance. No external pretrained model, extra data or large neural network was tested.
- Three evaluation tests pass. An independent subagent checked original labels, unique second coverage, fold separation, score arithmetic and raw-feature/context alignment. See EVALUATION_AUDIT.md and EVALUATION_AUDIT_CHECKS.json.

## Selected submission artifact

An unchanged version of the selected classifier is fitted on 60,000 sampled seconds from nights 0–8. Night 9 is reserved for cutoff calibration, with no refit afterwards. The checked submission contains all 145,260 test identifiers exactly once, in sample order, and binary predictions. It has not been uploaded. The existing public Kaggle score remains 0.16500 from the first baseline.

## Exact reproducibility

- TODO.md: completed work and follow-ups. AGENTS.md: project rules. configs/cv.json: exact split definitions.
- experiment_registry.json: every complete configuration, feature definition, estimator settings, per-fold thresholds, pooled and per-night results.
- reports/anomaly/: detector-specific details and per-night predictions. reports/supervised/ and reports/wavelet_context/: complete predictions and branch reports.
- logs/: progress, commands, execution logs and environment versions. requirements.txt pins the environment.
- artifacts/selected/: saved model, exact fit sample, manifest, calibration predictions and checked submission.

## Reproduce from project root

```sh
PYTHONPATH=src .venv/bin/python experiments/references.py
.venv/bin/python experiments/supervised.py
PYTHONPATH=src .venv/bin/python experiments/wavelet_context.py
.venv/bin/python experiments/anomaly.py
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python experiments/train_selected.py
.venv/bin/python experiments/summarize.py
```

## Next experiments

Use multiple inner calibration nights to stabilize thresholds; assess a selected pipeline on genuinely new nights before making a strong generalization claim. Try longer autoencoder training with convergence monitoring before expanding model size.
