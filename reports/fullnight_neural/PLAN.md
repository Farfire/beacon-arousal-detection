# Approach 31 plan: full-night neural ensemble (preregistered 2026-12-11, before any score)

**Hypothesis (from a friend's description, untested here):** second-by-second segmentation over whole nights, with physiological features normalized night by night, a GRU + CNN + U-Net probability average and an F1-maximizing threshold, improves arousal detection. The friend's reported 0.86 uses an unknown metric and test set; it is not a target and is not comparable.

## Audit of existing work

| Item | Status before this campaign |
|---|---|
| Public champion | `hgb_multiscale_combined_smooth5`, Kaggle public F1 **0.745** (historical, hidden test nights 10-14). Local V1 F1 0.743295. |
| Local V1 champion | HGB + CatBoost depth 6, equal weight, 5-s mean (`normalized_catboost_hgb_equalweight`), V1 pooled F1 **0.747288**, AP 0.846310. Kaggle 0.65459 when submitted (approach 10). |
| 0.7987 | Approach 26 DINOv2 LoRA added to the temporal queue + U-Net decoder. Exploratory V1 development score after many variants on the same 10 nights; never submitted; not a Kaggle or held-out estimate. Its continuous score banks and the approach 22/23 queue/U-Net score files are missing (FINDINGS, 30 Nov), so it cannot be replayed or blended here. |
| Neural on features | Approaches 28-30: BiTCN/BiGRU on 502 multiscale features with 60k masked V1 targets. Standalone F1 0.65-0.70, AP gains in blends, but probability saturation and calibration swings made thresholded blends lose F1. Logit blending regressed. |
| U-Net | Only inside approach 23's decoder (0.7841, missing score files). No standalone U-Net on per-second features. |

## Protocols (reported separately, never mixed)

1. **V1** (`configs/cv.json`, unchanged): 3 whole-night folds, 1 calibration night per fold, every validation second scored. Trees use the exact 60,000-second sample. Neural models see contiguous fit-night sequences but their loss uses only those same 60,000 sampled seconds.
2. **LONO v1** (`configs/lono_v1.json`, new): each of the 10 nights held out once. The other 9 split into 7 fit nights and 2 calibration nights (next two ids mod 10). Trees: 60,000 fit seconds, seed 42+fold. Neural: loss on every fit second. The held-out night is never used for any choice.

Matched baseline under both: the local V1 champion recipe above, rerun by `experiments/fullnight_trees.py` on HubIA CPU (2 threads per process).

## Inputs and normalization

Per-second `enriched_v1` features (12 channels x 4 amplitude + 6 relative band powers = 120, plus 6 expert-stage one-hots). Four normalizations of the 120 measurements:

| Name | Uses held-out night's signals? | Definition |
|---|---|---|
| `fitscaler` | No | Global mean/std fitted on the fold's fit nights only, clip ±12 |
| `robust` | Yes, whole night, label-free | Per-night (x - median) / max(IQR, .05), clip ±12 (project default) |
| `zscore` | Yes, whole night, label-free | Per-night (x - mean) / max(std, 1e-3), clip ±12 |
| `rankgauss` | Yes, whole night, label-free | Per-night rank -> standard-normal quantile |

Per-night methods use past and future seconds of the same night: offline only, not real-time.

## Models and grids

BiGRU (2 layers, hidden 64), temporal CNN (dilated residual, width 64, dilations 1-64, ~±254 s field), 1D U-Net (4 levels, 32-256 channels). Per-timestep LayerNorm. AdamW 1e-3, weight decay 1e-2, OneCycle over 32 epochs, checkpoints at epochs 4/8/16/32. Two seeds per configuration, probabilities averaged. Inference: windows of training length L, stride L/2, central half kept, every second of each held-out night.

- **Stage A (normalization):** 4 normalizations x 3 models, L=1024, pos_weight=sqrt(neg/pos), dropout 0.2.
- **Stage B (architecture):** normalization fixed by rule below; L in {256, 2048} x pos_weight in {1, sqrt(neg/pos)} x dropout in {0.1, 0.3}.
- **Stage B normalization rule (fixed now):** the normalization with the highest mean calibration-night F1 of its per-fold calibration-selected models across all LONO folds and the three models. This reuses nights held out in other folds; the stage B result is therefore exploratory.

## Selection, ensembles and thresholds (calibration nights only, per fold)

- Threshold: shared 201-quantile grid on concatenated calibration nights, `>=`, max F1.
- Per model family: pick the (configuration, epoch) with the highest calibration F1.
- `neural_ens_equal`: equal average of the three selected models. `neural_ens_weighted`: one of {1:1:1, 2:1:1, 1:2:1, 1:1:2} by calibration F1.
- `champion_plus_neural_equal`: 0.5 champion + 0.5 neural ensemble. `champion_plus_neural_weighted`: champion weight in {0.25, 0.5, 0.75} by calibration F1.

## Reporting and decision rule

Pooled, fold and per-night F1/precision/recall/AP, thresholds, choices, runtimes, versions and seeds; per-second predictions saved locally (git-ignored). Saturation (share of probabilities > 0.99 / < 0.01 on fit, calibration and held-out nights) and fit vs calibration loss at each checkpoint. A candidate counts as an improvement only if it beats the matched champion on pooled F1 under **both** protocols and on most nights. All scores are exploratory development scores. Kaggle: no submission unless that rule holds and RULES.md quota checks pass.

## Addendum 2026-12-11 21:40 CET (after stage A held-out scores, before any stage B score)

Stage A held-out scores were viewed before this addendum, so it is not blind. Stage B rule result: `rankgauss` ([norm_choice.json](norm_choice.json) computed from calibration nights only: mean calibration F1 rankgauss 0.7740, zscore 0.7720, fitscaler 0.7585, robust 0.7582).

Final primary candidate, fixed now: `champion_plus_neural_equal` built from the **rankgauss pool** (stage A L1024 config + the 16 stage B configs; per fold, per model, configuration and epoch chosen on calibration F1), equal-weight neural average, then 0.5/0.5 with the tree champion, threshold on calibration nights. The `any`-normalization pool from the original analysis code is reported alongside as a secondary result. Observed in stage A: choosing normalization per fold on calibration F1 (`any`) was worse on held-out nights than any fixed per-night normalization, which suggests that calibration-F1 selection over many candidates overfits the 1–2 calibration nights.

## Short-arousal loss weighting, 12 December 2026

Candidate C is the neural-only reference. Its exact local replay misses 85 of 190 annotated events lasting at most five seconds under leave-one-night-out (LONO). Short-event misses motivate a binary cross-entropy loss ablation. Event-level diagnostics complement the per-second competition metric, as in [Pitkänen et al.](https://doi.org/10.1093/sleep/zsag191). Their model uses different signals and labels.

Replace only TCN seeds 0 and 1 in C with fresh A100-trained pairs. Each pair uses the same seed, data, architecture, normalization and 32-epoch schedule. The treatment doubles loss weights on seconds belonging to annotated fit-night events of at most five seconds, applied on top of the original class weighting. The control uses the original weights. Keep the other three TCN seeds and all five GRU and U-Net seeds frozen. V1 retains its exact 60,000 supervised fit seconds. LONO uses all fit seconds. Checkpoints 4/8/16/32 and the final cutoff are selected on calibration nights, as for C.

Compare 52 fits (two seeds, two loss settings, thirteen folds). Report the exact C replay, paired A100 control and treatment. Require higher pooled F1 than both references under each protocol, improvement on at least six of ten LONO nights against the paired control, and fewer short misses without increasing LONO false-alarm runs against the same control before considering a final fit. Held-out labels are for evaluation only. Dual use of the ten development nights makes this exploratory. Public scores play no part in checkpoint, cutoff or model selection within the experiment.

Code: `experiments/fullnight_neural.py`, `experiments/fullnight_short.sbatch`, `experiments/fullnight_short_eval.py`.

## TCN input and schedule comparisons, 12 December 2026

Keep C's whole-night segmentation, rank-Gauss normalization, base TCN, and separated fit, calibration and validation nights. Test four conditions with fresh paired seeds 5 and 6 across both protocols (104 fits). The control uses 126 inputs and a 32-epoch OneCycle schedule. Compare 90 inputs (retain per-channel standard deviation, six spectral powers and stage indicators), feature-level spike suppression (replace isolated amplitude excursions of at least three normalized units when adjacent seconds agree within 0.5), and a 64-epoch OneCycle schedule on all features. The spike rule is label-free, uses one second of future context, and leaves relative band powers unchanged. It is an artifact hypothesis, since genuine transient features may also be affected. Use the same architecture and seeds for each condition.

Evaluate standalone TCN and the effect of adding its two members to C's existing five TCN seeds. Average the seven TCN probabilities, and retain equal architecture weights with C's frozen BiGRU and U-Net. Select the fresh TCN checkpoint and ensemble cutoff on calibration nights, with all treatments compared against the fresh-seed control and exact C. Keep only a lead that improves both protocols against both controls and improves a majority of LONO nights, subject to follow-up validation. Public F1 and outer validation labels do not pick checkpoints, weights or thresholds.

## Short-event specialist, 12 December 2026

Keep all of C's positive seconds. Consider only disjoint three-second windows around TCN peaks at or above half its calibration cutoff. Compare the prior neural-agreement rule with a learned verifier on those same windows. The separate depth-five CART classifier uses 174 features from a three-second local mean, its difference from a 15-second mean, and the original stage indicators. It trains on fit-night examples only, labeling annotated arousal seconds in three-to-five-second runs as positive. Longer events and background are negatives for the specialist. V1 uses the exact 60,000 fitted rows and LONO uses all fit seconds. Both arms use a calibration-only acceptance cutoff and can add zero proposals. The peak branch and specialist are offline. Evaluate F1, missed short events and unmatched false-alarm runs before considering a final fit.
