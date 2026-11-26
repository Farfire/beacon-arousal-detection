# Beacon channel and interaction experiments

2026-11-26. Same configs/cv.json, 60,000 uniformly sampled fit seconds, all calibration and validation seconds. Calibration-only thresholds on the common 201 quantiles. No stage labels or arousal labels enter per-night signal transforms, and each variant retrains the same estimator per fold. Exact 646-column reconstruction and historical scores are controls. Offline whole-night normalization and future context are inherited. Cached signals and predictions are private and excluded from Git.

## Prespecified screen

- Drop each of all 12 channels independently, rebuilding grouped summaries from the retained channels and removing the omitted channel's raw, normalized and spectral contrast columns.
- Test EEG alone, peripheral signals alone, no eyes, no eyes or heart, central EEG with chin, central EEG plus chin and eyes, mastoid-referenced EEG plus chin, and no expert stages.
- Test factor-of-four feature scaling for chin EMG as a rank-invariance control, factor-of-two physical chin gain, and factor-of-two EEG/factor-of-four chin gain. For physical gain, reconstruct the four homogeneous measures via expm1/scale/log1p before recomputing normalization and context. Ideal relative band powers are gain invariant; the original epsilon floor is retained as an approximation.
- Add derived power products and differences, signed waveform products, cross-spectrum coherence (after averaging cross- and autospectra over 3 seconds), or virtual EEG averages/differences with shared references. Compare all four and their combined feature set with the same all-channel screen.
- Screen HGB 80 iterations, 15 leaves, 63 bins, centered 5 s score smoothing. Each score is evaluated standalone and as 50% HGB plus 50% frozen CatBoost. The two scores are calibrated separately. Screen triples on V1. A stronger confirmation uses the historical 200-iteration defaults for all-channel control and highest candidates. Since selection reuses V1 nights, results remain exploratory.

Primary sources checked 2026-11-26. [DeepSleep](https://www.nature.com/articles/s42003-020-01542-8) motivates EMG and reduced montages, [Ehrlich et al.](https://www.nature.com/articles/s41598-024-67022-9) motivates EEG/EOG/EMG and temporal fusion, and [sleep EEG synchronization](https://www.sciencedirect.com/science/article/pii/S1746809420300513) motivates frequency-specific interactions. Different cohorts, scoring conventions, and montages prevent direct score transfer. No external signals or weights are used.

## Additional attempts from the roadmap

Test a compact offline temporal U-Net trained on Beacon from scratch. Keep the exact V1 samples and a common 12-epoch optimiser budget. Compare all 646 features against the same inputs with post-standardization gains of ×2 on central EEG and chin EMG, and a small central EEG/chin/EOG montage. This gives learned weights a chance to respond to a gain change after normalization. The score blend uses 25% model probability and the frozen contrast reference, matching the prior temporal experiment's basic blend weight. Context spans future samples, and pooling alignment remains constant across train and inference blocks. The design follows the encoder/decoder idea in Ehrlich et al., without transplanting clinical weights or labels.

## Score combination and threshold transfer

Reproduce the preceding three-seed 25% arithmetic fusion from the frozen local model outputs. Hold that weight fixed and test logarithmic odds, probability geometric mean, and per-night percentile ranks. For arithmetic and logarithmic odds, also test a calibration objective averaging pooled F1 and mean F1 in calibration-night thirds. This checks whether a cutoff survives within-night shifts. Select all cutoffs on the same 201 calibration quantiles. To test whether a channel-ablation result complements the best previous model, append a fixed 10% share of each historical finalist to the reproduced 0.776 reference. No tuning against Kaggle.

Confirmation runs selected after reviewing the lightweight screen are the single EOG2 deletion, both eye-channel deletion, and power-envelope products. Retain the exact all-channel historical control for the comparisons.

For the two weaker pretrained ideas, rerun a targeted window test on 32 unlabeled detector proposals per calibration/validation night. Use autonomous anchors from the frozen detector plus the fixed spectral detector, with the same choices for all candidate models. Compare SmolVLM A/B and six-variate Timestral 5M forecasting of EEG/chin band powers against straightforward band-change and persistence controls. Use calibration-only cutoffs and report window metrics, separate from full-night scores. The cached model revisions, source license and general-model suitability are inherited from the first pilot (SmolVLM Apache 2.0, Timestral modified MIT). Forecasting uses at most three seconds beyond the candidate; the vision crop uses a 12 s centered window. No remote model calls.

Evaluate each finalist addition with both the ordinary and the calibration-thirds threshold, using the same two rules as the unmodified three-seed control.

The CPU U-Net attempts were stopped for runtime before any validation scores. The same architecture, optimizer, fit sample and 12-epoch budget moved to the local Apple GPU. Exact numerical agreement of block and whole-sequence inference is checked on the selected device.

After comparing the U-Nets, apply the same fixed 10% addition check to the all-channel and five-channel network scores. Use ordinary and thirds-robust calibration exactly as for the tree finalists. The weighted network is recorded in its matched standalone and historical-blend controls.
