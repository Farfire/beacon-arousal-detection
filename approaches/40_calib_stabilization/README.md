# Approach 40 — Calibration Threshold Stabilization & Temperature-Calibrated Fusion on the 5-Seed Onset-Contrast Neural Ensemble

- **Date:** 2026-12-25
- **Branch:** `experiment/2026-12-25-calib-stabilization` (preregistration `6883591`, implementation `81fd6ad`, final `c415f106bbde88e10003d06c90c50e1ad62828f2`, unmerged)
- **Protocols:** Unchanged V1 (`configs/cv.json`, 60,000 sampled fit seconds/fold) and unchanged LONO (`configs/lono_v1.json`, all fit seconds/fold), all 281,520 labelled seconds, CPU only, strictly 2 CPU threads, zero model retraining (`78.94 s`, 0 warnings).
- **Status:** **Primary failed LONO per-night gate; preregistered secondary `A40_both_plateau99_infer_wake` is the new strongest balanced exploratory lead** (no auto-promotion; ZERO Kaggle submissions — live Kaggle access blocked).

## What was tested

Approach 39 showed that swapping ONLY TCN to 5-seed `TCN_onset15_s04` (and `TCN_onset5_15_s04`) pushed LONO F1 past `0.80` (`0.80002` / `0.80225`), but raw 201-quantile argmax thresholding suffered a severe LONO fold-3 threshold drop (`0.4215 -> 0.2329`, Night 3 `-0.03542`). Approach 40 evaluated 12 preregistered calibration-only variants (3 frozen controls + 5 Base A `onset15` + 4 Base B `both_onset`) comparing contiguous 5-minute (`300 s`, `B=200`) block-bootstrap F1 averaging (`blockboot`, prespecified primary), 99%-plateau median thresholding (`plateau99`), and per-architecture calibration-only NLL temperature scaling paired with Lipton–Elkan plug-in expected-F1 (`plugin_ef1`), all with zero-recalibration inference-only Wake masking.

## Key results (exploratory development scores)

| Variant | V1 F1 | V1 AP | LONO F1 | LONO P | LONO R | LONO AP | LONO Up (Worst) | LONO FA Runs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C_infer_wake_mask` (ctrl) | 0.73348 | 0.85756 | 0.79443 | 0.80232 | 0.78668 | 0.88379 | 0/10 (`+0.00000`) | 175 |
| `A39_onset15_201_infer_wake` (ctrl) | 0.74877 | 0.87105 | 0.80002 | 0.77469 | 0.82707 | 0.89139 | 6/10 (`-0.03542`) | 196 |
| `A40_onset15_blockboot_infer_wake` (**Primary**) | 0.76148 | 0.87105 | 0.80002 | 0.77469 | 0.82707 | 0.89139 | 6/10 (`-0.03542`) | 196 |
| `A40_onset15_plateau99_infer_wake` | 0.75745 | 0.87105 | 0.80207 | 0.80025 | 0.80390 | 0.89139 | **8/10** (`-0.02176`) | 171 |
| **`A40_both_plateau99_infer_wake` (Best balanced)** | 0.76519 | 0.87037 | **0.80209** | **0.80666** | 0.79757 | 0.89176 | 7/10 (**`-0.01343`**) | **155** |
| `A40_onset15_temp_plugin_infer_wake` | **0.78606** | **0.87244** | 0.80073 | 0.75066 | 0.85796 | **0.89581** | 5/10 (`-0.06806`) | 215 |
| `A40_both_temp_blockboot_infer_wake` | 0.75911 | 0.87175 | 0.80101 | 0.78222 | 0.82074 | **0.89590** | 5/10 (`-0.03133`) | 185 |

- **Primary outcome:** `blockboot` improved V1 (`0.74877 -> 0.76148`) but picked identical LONO thresholds to `raw201` (`0.80002`, `6/0/4`, Night 3 `-0.03542`), falsifying single-block noise as the cause of fold 3's drop.
- **Plateau-99 solution:** Taking the median of the 99% calibration-F1 plateau shifted fold 3's threshold from `0.2329/0.2419` to `0.3639/0.3722`, flipping Night 3 from `-0.03542/-0.03239` to `+0.01260/+0.00896`. `A40_both_plateau99_infer_wake` achieved `10/10` improved V1 nights (`0.76519`, worst `+0.00021`) and `7/10` improved LONO nights (`0.80209`, worst `-0.01343`, FA `175 -> 155`, short misses `85 -> 83/190`), satisfying every numerical bar of the gate as a preregistered secondary.
- **AP record:** Per-architecture NLL temperature scaling reached **`0.89590` LONO AP** (new Beacon record), though `plugin_ef1` suffered cross-night calibration variance on LONO (`-0.06806` worst night) despite hitting `0.78606` V1 F1.
- **Audit:** Independent audit passed (`reports/calib_stabilization/audit.json`, `max_ctrl_diff = 0.00e+00`, `max_metric_diff = 0.00e+00`, 24 CSVs, 5/5 synthetic tests).

## Scripts & reports

- Code on branch `experiment/2026-12-25-calib-stabilization`: [`experiments/calib_stabilization_eval.py`](https://github.com/Farfire/beacon-arousal-detection/blob/c415f106bbde88e10003d06c90c50e1ad62828f2/experiments/calib_stabilization_eval.py), [`experiments/calib_stabilization_audit.py`](https://github.com/Farfire/beacon-arousal-detection/blob/c415f106bbde88e10003d06c90c50e1ad62828f2/experiments/calib_stabilization_audit.py).
- Reports on `main`: [`PLAN.md`](../../reports/calib_stabilization/PLAN.md), [`RESULTS.md`](../../reports/calib_stabilization/RESULTS.md), [`summary.json`](../../reports/calib_stabilization/summary.json), [`audit.json`](../../reports/calib_stabilization/audit.json).
