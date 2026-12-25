# Approach 40 Results — Calibration Threshold Stabilization & Temperature-Calibrated Fusion on the 5-Seed Onset-Contrast Neural Ensemble

**Date:** 2026-12-25
**Branch:** `experiment/2026-12-25-calib-stabilization`
**Preregistration commit:** `6883591` (`reports/calib_stabilization/PLAN.md`)
**Implementation commit:** `81fd6ad` (`experiments/calib_stabilization_eval.py`, `experiments/calib_stabilization_audit.py`)
**Runtime:** `78.94 s` (CPU only, strictly 2 CPU threads, zero model retraining, 0 warnings)
**Evaluation & audit:** `reports/calib_stabilization/summary.json`, `reports/calib_stabilization/audit.json` (**PASSED**, 24 gzipped CSVs, `281,520` seconds each, `max_ctrl_diff = 0.00e+00`, `max_metric_diff = 0.00e+00`, 5/5 synthetic unit tests)
**Outcome:** **Prespecified primary `A40_onset15_blockboot_infer_wake` failed its LONO per-night gate (`6/0/4`, worst `-0.03542`, LONO `0.80002`, V1 `0.76148`), falsifying single-block noise as the cause of fold 3's threshold jump. Preregistered secondary `A40_both_plateau99_infer_wake` (`plateau99` on `1/3 GRU + 1/6 TCN_onset15 + 1/6 TCN_onset5_15 + 1/3 UNet` + infer Wake mask) solved the fold-3 crash (`+0.04136` swing on Night 3) and met every single gate criterion (`0.76519` V1 `+0.03171`, `10/10` nights; `0.80209` LONO `+0.00766`, `7/10` nights, worst `-0.01343`, FA `175 -> 155`). Per-architecture NLL temperature scaling set a new Beacon LONO AP record (`0.89590`). No auto-promotion; ZERO Kaggle submissions (live Kaggle blocked).**

## 1. Headline Findings (Exploratory Development Scores)

1. **Block-bootstrap falsified on LONO, while `plateau99` solved the fold-3 threshold crash:**
   - Prespecified primary **`A40_onset15_blockboot_infer_wake`** (`300 s` block-bootstrap, `B = 200`) improved V1 substantially (`0.74877 -> 0.76148`, `+0.02800` vs `C_infer_wake_mask`, `9/10` nights, FA `240 -> 139`), but on LONO it picked the **exact same thresholds** as `raw201` (`0.80002`, `6/0/4`, Night 3 `thr = 0.23294`, `-0.03542`), failing the primary gate. This proves fold 3's low argmax on calibration nights `[4, 5]` was not an isolated single-block outlier, but rather the lower edge of a **wide flat 99% F1 plateau**.
   - Taking the **median of the 99% calibration-F1 plateau (`plateau99`)** centered the threshold cleanly on fold 3 (`0.23294 -> 0.36389` on `onset15`, `0.24186 -> 0.37222` on `both`), flipping Night 3 from `-0.03542` to **`+0.01260`** (`0.77082`) on `A40_onset15_plateau99_infer_wake` (`0.80207` LONO, **`8/10` nights improved**, worst `-0.02176` on Night 6) and from `-0.03239` to **`+0.00896`** (`0.76719`) on **`A40_both_plateau99_infer_wake`**.
2. **Strongest balanced lead to date (`A40_both_plateau99_infer_wake`, preregistered secondary):**
   - **V1:** **`0.76519`** (`+0.03171` vs `C_infer_wake_mask`, **`10/10` nights improved**, worst night **`+0.00021`**, FA runs `240 -> 139`, overlap FP `584 -> 453`).
   - **LONO:** **`0.80209`** (`+0.00766` vs `C_infer_wake_mask`, Precision **`0.80666`**, Recall `0.79757`, AP **`0.89176`**, **`7/10` nights improved**, worst night **`-0.01343`** on Night 6, FA runs `175 -> 155`, overlap FP `679 -> 675`, short misses `85 -> 83/190`).
   - Because this was a preregistered secondary rather than the prespecified primary, it is retained as our **strongest exploratory lead** (not auto-promoted).
3. **New all-time Beacon LONO AP record (`0.89590`) via per-architecture NLL temperature scaling, and Lipton–Elkan plug-in EF1 trade-off:**
   - Fitting calibration-only NLL temperatures (`GRU_C` mean $T=1.132$, `TCN_onset15` $T=1.702$, `TCN_onset5_15` $T=1.722$, `UNet_C` $T=0.832$) lifted threshold-free LONO AP to **`0.89581`** (`onset15_temp`, `+0.01202` vs `C_infer_wake_mask`) and **`0.89590`** (`both_temp`, `+0.01211`), and V1 AP to **`0.87244`**.
   - Pairing temperature scaling with **Lipton–Elkan plug-in expected-F1 (`plugin_ef1`)** jumped V1 F1 to **`0.78606`** (`+0.05258`, short misses `83 -> 63/190`) and reached `0.80073` LONO (`short_miss = 60/190`, Recall `0.85796`), but suffered cross-night calibration variance on LONO (Precision `0.75066`, worst night `-0.06806`), confirming that `plateau99` on uncalibrated probabilities is far more stable across unseen nights.

## 2. Pooled Results — V1 (`configs/cv.json`) and LONO (`configs/lono_v1.json`)

| Variant | V1 F1 | V1 AP | V1 Up | V1 Short Miss | LONO F1 | LONO P | LONO R | LONO AP | LONO Up (Worst) | LONO Short Miss | LONO FA Runs | LONO Overlap FP s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C_infer_wake_mask` (ctrl) | 0.73348 | 0.85756 | 0/10 | 83/190 | 0.79443 | 0.80232 | 0.78668 | 0.88379 | 0/10 (`+0.00000`) | 85/190 | 175 | 679 |
| `A39_onset15_201_infer_wake` (ctrl) | 0.74877 | 0.87105 | 9/10 | 81/190 | 0.80002 | 0.77469 | 0.82707 | 0.89139 | 6/10 (`-0.03542`) | 67/190 | 196 | 872 |
| `A39_both_201_infer_wake` (ctrl) | 0.76519 | 0.87037 | 10/10 | 90/190 | 0.80225 | 0.78273 | 0.82276 | 0.89176 | 7/10 (`-0.03239`) | 71/190 | 183 | 838 |
| **`A40_onset15_blockboot_infer_wake` (Primary)** | 0.76148 | 0.87105 | 9/10 | 90/190 | 0.80002 | 0.77469 | 0.82707 | 0.89139 | 6/10 (`-0.03542`) | 67/190 | 196 | 872 |
| `A40_onset15_plateau99_infer_wake` | 0.75745 | 0.87105 | 9/10 | 86/190 | 0.80207 | 0.80025 | 0.80390 | 0.89139 | **8/10** (`-0.02176`) | 78/190 | 171 | 712 |
| `A40_onset15_temp_201_infer_wake` | 0.74621 | **0.87244** | 8/10 | 78/190 | 0.79121 | 0.77809 | 0.80479 | 0.89581 | 5/10 (`-0.06170`) | 75/190 | 185 | 805 |
| `A40_onset15_temp_plugin_infer_wake` | **0.78606** | **0.87244** | 8/10 | **63/190** | 0.80073 | 0.75066 | 0.85796 | 0.89581 | 5/10 (`-0.06806`) | **60/190** | 215 | 1099 |
| `A40_onset15_temp_blockboot_infer_wake` | 0.74621 | **0.87244** | 8/10 | 78/190 | 0.79121 | 0.77809 | 0.80479 | 0.89581 | 5/10 (`-0.06170`) | 75/190 | 185 | 805 |
| `A40_both_blockboot_infer_wake` | 0.76519 | 0.87037 | 10/10 | 90/190 | **0.80225** | 0.78273 | 0.82276 | 0.89176 | 7/10 (`-0.03239`) | 71/190 | 183 | 838 |
| **`A40_both_plateau99_infer_wake` (Best balanced)** | 0.76519 | 0.87037 | **10/10** | 90/190 | 0.80209 | **0.80666** | 0.79757 | 0.89176 | 7/10 (**`-0.01343`**) | 83/190 | **155** | **675** |
| `A40_both_temp_plugin_infer_wake` | 0.78565 | 0.87175 | 8/10 | 64/190 | 0.79669 | 0.74171 | **0.86049** | **0.89590** | 5/10 (`-0.06429`) | **60/190** | 219 | 1161 |
| `A40_both_temp_blockboot_infer_wake` | 0.75911 | 0.87175 | 8/10 | 90/190 | 0.80101 | 0.78222 | 0.82074 | **0.89590** | 5/10 (`-0.03133`) | 73/190 | 185 | 832 |

## 3. LONO Per-Night Breakdown (vs `C_infer_wake_mask`)

| Night | `C_infer_wake_mask` | `A40_onset15_blockboot` (Primary) | `A40_onset15_plateau99` | `A40_both_plateau99` (Best balanced) |
|---:|---:|---:|---:|---:|
| 0 | 0.80323 | 0.84121 (`+0.03798`) | 0.83532 (`+0.03209`) | 0.83456 (`+0.03133`) |
| 1 | 0.81366 | 0.81356 (`-0.00010`) | 0.83796 (`+0.02430`) | **0.84334** (`+0.02968`) |
| 2 | 0.78591 | 0.78768 (`+0.00177`) | 0.78768 (`+0.00177`) | 0.77989 (`-0.00602`) |
| 3 | 0.75822 | 0.72280 (`-0.03542`, thr `0.2329`) | **0.77082** (`+0.01260`, thr `0.3639`) | 0.76719 (`+0.00896`, thr `0.3722`) |
| 4 | 0.63765 | 0.65150 (`+0.01385`) | 0.65150 (`+0.01385`) | 0.65026 (`+0.01260`) |
| 5 | 0.88901 | 0.90082 (`+0.01181`) | **0.90117** (`+0.01216`) | 0.90022 (`+0.01121`) |
| 6 | 0.77592 | 0.78119 (`+0.00528`) | 0.75416 (`-0.02176`) | 0.76249 (`-0.01343`) |
| 7 | 0.79556 | 0.79646 (`+0.00090`) | 0.79646 (`+0.00090`) | 0.80045 (`+0.00489`) |
| 8 | 0.84135 | 0.82946 (`-0.01189`) | 0.82946 (`-0.01189`) | 0.83172 (`-0.00964`) |
| 9 | 0.77241 | 0.76976 (`-0.00265`) | 0.77462 (`+0.00221`) | 0.77288 (`+0.00047`) |

## 4. Limitations & Next Hypothesis (Untested)

- **Limitations:** All 10 labelled nights have been reused across selection rounds (exploratory development scores only). `A40_both_plateau99_infer_wake` was a preregistered secondary rather than the primary. Only `TCN` has been upgraded to `enriched_onset15` / `enriched_onset5_15`; `BiGRU` and `1D U-Net` remain on 126-channel `enriched_v1` pending HubIA DGX GPU access.
- **Next hypothesis (untested):**
  1. Once HubIA DGX GPU access is restored, train **5-seed `BiGRU` on `enriched_onset15`** and a **regularized/bottlenecked `1D U-Net` (`246 -> 64` 1×1 projection + `dropout=0.25–0.30`)** on `enriched_onset15`, evaluated with `plateau99` + zero-recalibration inference-only Wake masking (and test whether `temp_scaled + plateau99` converts the `0.89590` LONO AP record into `>= 0.805` LONO F1 without night-to-night variance).
  2. Once live Kaggle access/quota is verified, prepare a single final-fit submission comparing `C_infer_wake_mask` vs `A40_both_plateau99_infer_wake` (`1/3 GRU_C + 1/6 TCN_onset15 + 1/6 TCN_onset5_15 + 1/3 UNet_C` + `plateau99` + infer Wake mask).
