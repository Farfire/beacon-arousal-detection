# Extended Beacon research campaign

Start 2026-11-26 Europe/Paris. Target at least two hours of active experimentation and verification. Checkpoint each configuration so interrupted processes can resume. All files containing scores for individual seconds, training features, or weights stay under the ignored artifact directory.

## A. Audit sensitivity of frozen models

Reproduce the preceding 0.784055 score from frozen V1 inputs. Cross-tabulate performance when a fixed trained model takes its threshold from a different held-out recording. Keep this diagnostic separate from V1. Every rotated threshold comes from a night that the fixed model did not fit, and its scored test nights are disjoint. These experiments use historical validation labels and cannot serve as model selection or independent validation.

## B. Nested model search

Folds, standard 60,000-second fit samples, and the full validation recordings remain from configs/cv.json. Within each outer fit set choose the first, middle and last recording IDs. Rotate the three through test and calibration, using the next ID cyclically for calibration, and train on the remaining fit recordings only. Each inner fit uses 60,000 uniformly sampled labelled seconds where available. Fixed inner seeds derive from the outer group and rotation. Select using mean inner test average precision, then transferred F1 and lexicographic name for deterministic ties. Refit the winning candidate per estimator family, with the original outer fit sample and calibration night. Compare the selected single model, family mean and a fixed 25% share of the family mean in the frozen 0.784 reference. No candidate selection uses outer validation or the external leaderboard.

32 configurations from four estimator families (HGB, CatBoost, LightGBM, XGBoost), two estimator capacities, two positive-class weighting strengths (square root or full class ratio) and two feature views. Every model applies fixed five-second centered probability smoothing. Feature views are the original 646-column contrast bank and the original bank plus late-stage-conditioned spectral descriptors from the same recordings. The new view uses 1/4/12-second band power, stage-specific per-recording median contrasts, spectral balance ratios, and expert stage age/turnover. Signal-only per-recording transforms can use the entire record and are declared offline. No labelled validation or calibration seconds enter any fitted transform.

## C. Distinct signal models and event processing

An additional model will learn a frequency encoder directly from spectrogram time series. Compare training losses that favour boundaries or overlap with the same V1 labels and held-out nights. Evaluate new decoder policies only with thresholds set on calibration or frozen a priori. Select and record finalists from the measured experiment families, including short-event and false-alert trade-offs. Leave the original index champions intact until promotion criteria are satisfied.

Sources checked 2026-11-26. [Clinical multi-scorer arousal comparison](https://doi.org/10.1093/sleep/zsag191), [spectrogram U-Net abstract](https://doi.org/10.1093/sleep/zsag091.0342), and [duration-penalized segmentation abstract](https://doi.org/10.1093/sleepadvances/zpag103.041) motivate the distinct signal model and explicit duration analysis. [LightGBM 4.6.0](https://lightgbm.readthedocs.io/en/v4.6.0/Parameters.html) and [XGBoost 3.1](https://xgboost.readthedocs.io/en/release_3.1.0/parameter.html) document the histogram variants. No patient data, weights or internet calls are used in training.

### Spectrogram family details

Eight fixed runs use two views (35 frequency bins of log PSD per channel plus supplied stages, or the same spectrum plus the historical 646 features), two temporal widths (32 and 64), and two objectives (weighted binary cross-entropy or focal loss with a small Dice overlap term). Keep separate onset and offset training heads and restrict their loss to neighbouring labels contained in the standard fit sample. Two shared learned frequency convolutions precede left/right dilated temporal blocks at 1, 2, 4, 8 and 16 seconds. Use 16 epochs and fixed cosine learning-rate decay. All runs are offline, and every checkpoint is trained only on fit nights. Validate full nights and compare a fixed 25% mixture with the frozen temporal reference. The output score timestamps align to the original positive labels.

### Event decoding

Try hysteresis with exit cutoffs 0.5 and 1.0 logit units below the entry threshold. An alert grows through a contiguous region above the exit cutoff only if the region includes at least one entry second. Also try an offline interval optimizer with 2–24 or 3–24 second durations and one logit unit entry cost, and 2–36 or 3–36 seconds with costs two and three respectively. Its output maximizes the sum of log-odds evidence across non-overlapping predicted intervals separated by one background second. Two-second events remain allowed in half the policies. Each policy picks its cutoff from the standard calibration night and 201 quantiles on the unchanged score, and compares on the original V1 validation recordings. The interval restrictions are fixed informed diagnostics, not inferred scoring rules. Run on frozen contrast/queue/queue+U-Net scores and the nested family fusion when available. Keep exact score-based controls. Report missed short events and false alerts, with decisions and margins kept distinguishable.

## D. Difficulty weighting with cross-fitted predictions

A small HGB predicts each outer fit recording from the other outer fit recordings. Use only those out-of-night scores as difficulty indicators. Retrain two exact-fit-sample HGB controls and fixed weighting variants: ordinary class balance, hard negatives, errors in both classes, night-balanced classes, and a downweighting sensitivity check. Match controls for the original and expanded feature views. No example is added to the 60,000 labelled outer fit seconds. Evaluation and calibration remain on the original held-out recordings. The previous all-channel reference stays frozen for a fixed mixture.

## E. Split and calibration stress with fresh refits

Four separate five-fold splits are fixed label-blind before scoring. Pair recordings in interleaved order, adjacent order and two fixed permutations. Each outer group holds out a distinct two-night test pair and one calibration night. Seven fit nights and the exact 60,000 uniform label sampling differ from V1's split. Refit the historical HGB and CatBoost control, three temporal-queue seeds and the full-channel U-Net in every group, with original settings. Repeat the unmodified controls and the new hysteresis/interval policies within each protocol. These are new comparisons on the same cohort of ten recordings, correlated across splits. Compare paired improvements across split roles and report no independent-person claim. GPU and CPU stages checkpoint each learner.

The user extended the work through 00:00 on November 27 Europe/Paris. Run in this session and preserve outstanding job status at the deadline. Keep scheduled research and uploads untouched.
