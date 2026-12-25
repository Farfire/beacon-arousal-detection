# Approach 42 plan: fused two-rate models and a raw-waveform model

**Preregistered 2026-12-25 while Approach 41 was training.** Seen before writing: some calibration-night AP values of Approach 41 fits in the training log. Not seen: any held-out score of a new model.

| Name | Input | Architecture |
|---|---|---|
| `fuse4_tcn`, `fuse4_gru` | 4 Hz spectral (Approach 41) + 1 Hz `enriched_onset15` | both front ends concatenated, then dilated TCN or BiGRU, dropout 0.2 |
| `fuse4_tcn_aug` | same | `fuse4_tcn` + whole-channel dropout (probability 0.15 per channel and training window) |
| `raw_tcn` | 100 Hz waveforms, 12 channels (0.3 to 45 Hz) + EMG (chin muscle) envelope, per-night robust scale | strided convolutions 100 to 1 Hz, then dilated TCN, dropout 0.2 |

Training recipe, protocols, seeds (5), calibration rule and decision thresholds are those of Approach 41. **Primary `A42_all`:** the Approach 41 primary with a sixth equal-weight group `(fuse4_tcn, fuse4_gru, fuse4_tcn_aug)` and a seventh `(raw_tcn)`. Secondary: `A42_no_raw`, each model alone, and `fuse4_tcn_aug` against `fuse4_tcn` as a single-variable test of channel dropout.

## Addendum, 2026-12-25 10:21 CET, after seeing 1-seed held-out Approach 41 scores

Exploratory, therefore not blind: with one seed per new model, the averaged calibrated probabilities were too soft (plug-in threshold too low, LONO precision 0.737). A second-stage boundary refiner (`experiments/doctors_stack.py`: logistic regression and boosted trees on all models' logits over +-8 s, fitted on calibration nights only) gave LONO F1 0.8105 against 0.8014 for the plain average. An error breakdown on CV10 showed boundaries cost the most F1 (exact boundaries for detected events would lift 0.816 to 0.904).
