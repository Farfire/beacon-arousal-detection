# Approach 33: Structured Temporal Decoding and AASM-Constrained Postprocessing on Frozen Candidate C

**Date:** 2026-12-14  
**Status:** Exploratory; not promoted (candidate C retained at `0.75953` public F1; zero Kaggle submissions)  
**Code branch:** [`experiment/2026-12-14-neural-decoding`](https://github.com/Farfire/beacon-arousal-detection/tree/9243fe5638a4bb7b93d8dafe6fd4959aa85ccfca) (preregistration `163afed`, final `9243fe5`)  
**Reports:** [PLAN.md](../../reports/neural_decoding/PLAN.md) · [RESULTS.md](../../reports/neural_decoding/RESULTS.md) · [summary.json](../../reports/neural_decoding/summary.json) · [audit.json](../../reports/neural_decoding/audit.json)

## What was tested
Eight prespecified decoding and combination variants applied to the exact frozen 5-seed probability banks of neural-only Candidate C (Approach 31: BiGRU + dilated TCN + 1D U-Net on rank-Gauss `enriched_v1` features), with zero retraining and strictly calibration-only parameter selection:
1. `C_pointwise` (matched control, reproducing Candidate C to `0.00e+00` delta)
2. `C_wake_mask` (zero probabilities during annotated Wake, verified 0 positive fit seconds in every fold)
3. `C_smooth3` (centered 3-second moving average)
4. `C_aasm_morph` (close 1-second gaps, drop runs `< 3` s per AASM criteria)
5. `C_hysteresis_aasm` (**primary**: seed-and-grow hysteresis with `t_low = alpha * t_high`, `alpha in {1.00, 0.85, 0.75, 0.65}`, `min_dur = 3` s)
6. `C_smooth3_hysteresis`
7. `C_wake_hysteresis`
8. `C_logit_hysteresis` (clipped equal log-odds average of the 3 neural families + hysteresis)

## Validation protocol and scores
Evaluated on both `configs/cv.json` (V1, 3 folds) and `configs/lono_v1.json` (LONO, 10 folds) across all 281,520 labelled seconds:
- **Control `C_pointwise`:** V1 `0.72776` (AP `0.85182`) · LONO `0.78703` (AP `0.87830`)
- **Primary `C_hysteresis_aasm`:** V1 `0.75333` (`+0.02557`, 8/10 nights improved, FA runs `253 -> 187`) · LONO `0.78835` (`+0.00132`, 6/10 nights improved, FA runs `190 -> 135`, short misses `85 -> 102`, overlap FP seconds `741 -> 877`)
- **Wake masking `C_wake_mask`:** Improved threshold-free AP on both protocols (`0.85756` V1, `0.88379` LONO) and 8/10 LONO nights, but pre-grid zeroing collapsed ~40 of 201 calibration quantile points to `0.0`, causing a single-night threshold jump on LONO night 3 (`-0.0892`, pooled `0.78077`).

## Outcome
**Not promoted.** Primary `C_hysteresis_aasm` failed the prespecified LONO consistency gate (`6/10` vs `>= 7/10` nights required) because `min_dur = 3` s discarded 1–2 s threshold crossings of short (≤5 s) arousals while hysteresis tails increased overlap false-positive seconds. Independent audit passed (`max_metric_diff = 0.00e+00`, all 5 synthetic tests passed).

## Scripts
- `experiments/neural_decoding.py` (on branch `experiment/2026-12-14-neural-decoding`)
- `experiments/neural_decoding_audit.py` (on branch `experiment/2026-12-14-neural-decoding`)
