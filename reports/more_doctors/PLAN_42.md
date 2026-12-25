# Approach 42 plan: fused two-rate models and a raw-waveform model

**Preregistered 2026-12-25 while Approach 41 was training.** Seen before writing: some calibration-night AP values of Approach 41 fits in the training log. Not seen: any held-out score of a new model.

| Name | Input | Architecture |
|---|---|---|
| `fuse4_tcn`, `fuse4_gru` | 4 Hz spectral (Approach 41) + 1 Hz `enriched_onset15` | both front ends concatenated, then dilated TCN or BiGRU, dropout 0.2 |
| `fuse4_tcn_aug` | same | `fuse4_tcn` + whole-channel dropout (probability 0.15 per channel and training window) |
| `raw_tcn` | 100 Hz waveforms, 12 channels (0.3 to 45 Hz) + EMG (chin muscle) envelope, per-night robust scale | strided convolutions 100 to 1 Hz, then dilated TCN, dropout 0.2 |

Training recipe, protocols, seeds (5), calibration rule and decision thresholds are those of Approach 41. **Primary `A42_all`:** the Approach 41 primary with a sixth equal-weight group `(fuse4_tcn, fuse4_gru, fuse4_tcn_aug)` and a seventh `(raw_tcn)`. Secondary: `A42_no_raw`, each model alone, and `fuse4_tcn_aug` against `fuse4_tcn` as a single-variable test of channel dropout.
