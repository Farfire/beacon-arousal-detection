# Approach 41 plan: more model families ("more doctors") on onset-contrast and sub-second inputs

**Preregistered 2026-12-25, before any score of a new model.** Development scores only: all 10 labelled nights were already reused by earlier rounds, and today's Kaggle scores (which favoured temperature scaling + plug-in expected F1) were seen before this plan. That calibration rule was already defined in Approach 40; it is kept unchanged as the primary rule.

## Question

Does adding different architectures and a finer time resolution improve on the current ensemble, `A40_both_temp_plugin_infer_wake` (control)?

## New models (5 seeds each, epoch 32 fixed, no checkpoint selection)

All use Candidate C training: masked BCE with `pos_weight=sqrt(neg/pos)`, AdamW 1e-3, weight decay 1e-2, OneCycle, 32 epochs, 16,384 seconds per batch, per-night label-free rank-Gauss inputs.

| Name | Input | Architecture |
|---|---|---|
| `gru_o15` | 1 Hz, 246 columns (`enriched_onset15`) | Candidate C BiGRU, L=256, dropout 0.1 |
| `unet_o15bn` | same | 1x1 projection 246 to 64, dropout 0.3, then the Candidate C 1D U-Net, L=2048 |
| `conformer_o15` | same | 4 Conformer blocks (self-attention + depthwise convolution), width 96, rotary positions, L=256, dropout 0.2 |
| `sub4_tcn` | 4 Hz, 192 columns + stage | convolutions at 4 Hz, strided to 1 Hz, dilated TCN, L=256, dropout 0.2 |
| `sub4_gru` | same | same front end, BiGRU |

4 Hz input: for each of 12 channels, log power in 14 bands (1 s Hann window centred on each quarter second) plus log line length and log peak-to-peak of the quarter second. Rank-Gauss per night, stored as int8 (step 1/32). Uses up to 0.375 s of future signal at each frame; all models are offline and use future context anyway.

## Protocols

1. **V1** (`configs/cv.json`) and **LONO** (`configs/lono_v1.json`), unchanged. Per-fold temperature and threshold use that fold's calibration nights only.
2. **CV10** (new, `configs/cv10_v1.json`, reported separately): fit 9 nights, predict the held-out one. Temperature and threshold for night r come from the out-of-fold predictions of the other 9 nights. Those 9 models saw night r in training, so this is a mildly optimistic cross-fit, not strict nesting. Purpose: a threshold supported by 9 to 10 nights instead of 2 for the final Kaggle fit. Test-night probabilities (nights 10 to 14, no labels) are saved during training.

## Variants (temperature per model, plug-in expected F1, inference-only Wake mask)

- **Control:** `A40_both_temp_plugin_infer_wake`, must reproduce exactly.
- **Primary `A41_all`:** equal average of five groups: GRU (`GRU_C`, `gru_o15`), TCN (`TCN_o15`, `TCN_o5_15`), U-Net (`UNet_C`, `unet_o15bn`), Conformer, sub-second (`sub4_tcn`, `sub4_gru`); members averaged equally inside a group.
- **Secondary:** `A41_no_sub4`, `A41_sub4_plus_control` (0.5/0.5), each new model standalone, and primary with Platt scaling (temperature + bias), 3 s smoothing, `raw201` and `plateau99`.

## Decision rule

Primary passes if, against the control: LONO F1 at least +0.005, V1 F1 not lower, LONO AP higher, at least 6/10 LONO nights better, and worst LONO night no worse than -0.02. CV10 is supporting evidence. Kaggle scores are never used to choose.

## Addendum, 2026-12-25, after an evaluator plumbing test and before any real score of a new model

The plumbing test filled all new-model slots with copies of `TCN_o15`; it showed that a TCN-heavier mix of existing models scores higher (LONO AP about 0.901). The primary is unchanged. Two secondary variants added: `A41_onset_only` (drops the two old models without onset contrasts) and `A41_all_selfthr` (label-free plug-in threshold computed on the scored nights' own calibrated probabilities, no labels used).

Kaggle files: test probabilities are averaged over the 10 CV10 fold models x 5 seeds; temperatures and threshold come from the 10-night CV10 out-of-fold predictions.
