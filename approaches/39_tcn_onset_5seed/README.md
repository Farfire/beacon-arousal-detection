# Approach 39 — 5-Seed TCN-Only Onset-Contrast Upgrade (`enriched_onset15`) and Multi-Window (`past-5s + past-15s`) Ablation

- **Date:** 2026-12-24
- **Branch:** `experiment/2026-12-24-tcn-onset-5seed` (preregistration `b741ba6`, implementation `82f00db`, final `345128c7db1f8d0d291f11654bf95898477bdb6a`, unmerged)
- **Protocols:** Unchanged V1 (`configs/cv.json`, 60,000 sampled fit seconds/fold) and unchanged LONO (`configs/lono_v1.json`, all fit seconds/fold), all 281,520 labelled seconds, strictly 2 CPU threads.
- **Status:** **Strong exploratory lead** (no auto-promotion; ZERO Kaggle submissions — live Kaggle access blocked).

## What was tested

Approach 38 showed that appending 120 strictly causal pre-`rankgauss` past-15 s onset contrasts (`M_t - mean(M_{t-15..t-1})`) strongly improved `TCN` (`+0.020` LONO with 2 seeds) while hurting `1D U-Net` (`-0.010` LONO). Approach 39 isolated this upgrade strictly to `TCN` at full 5-seed parity (`s0..s4`, reusing verified Approach 38 `s0, s1` + training `s2, s3, s4`, 39 fits) and tested a 5-seed multi-window `past-5s + past-15s` TCN (`cin = 366`, 65 fits; 104 new MPS fits total, `3,094.9 s`, 0 warnings), swapping ONLY `TCN` inside 5-seed Candidate C while keeping 126-channel `BiGRU` and `1D U-Net`, paired with zero-recalibration inference-only Wake masking.

## Key results (exploratory development scores)

| Variant | V1 F1 | V1 AP | LONO F1 | LONO AP | LONO Short Miss | LONO FA Runs |
|---|---:|---:|---:|---:|---:|---:|
| `TCN_base_s04` (5-seed ctrl) | 0.72803 | 0.84239 | 0.77296 | 0.87830 | 74/190 | 329 |
| `TCN_onset15_s04` (5-seed) | 0.74363 | 0.86642 | **0.79347** | **0.89194** | 68/190 | 260 |
| `TCN_onset5_15_s04` (5-seed) | 0.76257 | 0.85433 | 0.79304 | 0.88570 | 74/190 | 256 |
| `C_infer_wake_mask` (lead ctrl) | 0.73348 | 0.85756 | 0.79443 | 0.88379 | 85/190 | 175 |
| **`C_replace_tcn_onset15_5seed_infer_wake` (Primary)** | 0.74877 | **0.87105** | **0.80002** | 0.89139 | **67/190** | 196 |
| `C_replace_tcn_both_onset_5seed_infer_wake` (diag) | **0.76519** | 0.87037 | **0.80225** | 0.89176 | 71/190 | 183 |

- **1-to-1 matched 5-seed TCN:** `TCN_onset15_s04` beat `TCN_base_s04` by **`+0.02051` LONO F1** (`8/10` nights improved, worst `-0.00915`) and reached **`0.89194` LONO AP** (highest standalone AP in Beacon, exceeding 15-model `C_infer_wake_mask`).
- **Primary gate:** Passed both pooled gates (`+0.00560` LONO, `+0.01530` V1) and cut LONO short misses `85 -> 67/190`, but missed the strict per-night gate (`6/0/4` vs `>= 7/10`, worst `-0.03542` on Night 3) because LONO fold 3's 2-night calibration threshold dropped `0.4215 -> 0.2329`.
- **Audit:** Independent audit passed (`reports/tcn_onset_5seed/audit.json`, `max_metric_diff = 0.00e+00`, 24 CSVs, 26 archived + 104 new models, 10/10 synthetic tests, exact `0.00e+00` control reproduction).

## Scripts & reports

- Code on branch `experiment/2026-12-24-tcn-onset-5seed`: [`experiments/tcn_onset_5seed_train.py`](https://github.com/Farfire/beacon-arousal-detection/blob/345128c7db1f8d0d291f11654bf95898477bdb6a/experiments/tcn_onset_5seed_train.py), [`experiments/tcn_onset_5seed_eval.py`](https://github.com/Farfire/beacon-arousal-detection/blob/345128c7db1f8d0d291f11654bf95898477bdb6a/experiments/tcn_onset_5seed_eval.py), [`experiments/tcn_onset_5seed_audit.py`](https://github.com/Farfire/beacon-arousal-detection/blob/345128c7db1f8d0d291f11654bf95898477bdb6a/experiments/tcn_onset_5seed_audit.py).
- Reports on `main`: [`PLAN.md`](../../reports/tcn_onset_5seed/PLAN.md), [`RESULTS.md`](../../reports/tcn_onset_5seed/RESULTS.md), [`summary.json`](../../reports/tcn_onset_5seed/summary.json), [`audit.json`](../../reports/tcn_onset_5seed/audit.json).
