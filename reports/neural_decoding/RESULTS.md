# Approach 33 Results: Structured Temporal Decoding and AASM-Constrained Postprocessing on Frozen Candidate C (2026-12-14)

All scores are **exploratory development scores** on the 10 labelled nights (reused across prior approaches), evaluated on the exact frozen 5-seed neural score banks of Candidate C (Approach 31, `experiment/2026-12-11-fullnight-neural`, `b5af0ef`). Zero retraining, zero external downloads, and zero Kaggle submissions occurred. [Preregistered plan](PLAN.md) · [Aggregate metrics](summary.json) · [Independent audit](audit.json) · Code on branch `experiment/2026-12-14-neural-decoding`.

---

## 1. Summary Table (V1 and LONO)

Matched control `C_pointwise` reproduced historical Candidate C to `0.00e+00` float delta on both protocols (`0.72776` V1, `0.78703` LONO).

### V1 (`configs/cv.json`, 3 folds, 1 calibration night/fold)

| Candidate | Pooled F1 | Precision | Recall | AP | Nights > C | Short misses (≤5 s) | Unmatched FA runs | Overlap FP sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C_pointwise` (Control) | 0.72776 | 0.75996 | 0.69819 | 0.85182 | – | 83/190 | 253 | 640 |
| `C_wake_mask` | 0.73449 | 0.77183 | 0.70060 | **0.85756** | 6/10 | **83/190** | 242 | **587** |
| `C_smooth3` | 0.73244 | 0.76445 | 0.70300 | 0.85218 | 7/10 | 91/190 | 191 | 700 |
| `C_aasm_morph` | 0.72757 | 0.76625 | 0.69262 | 0.85182 | 4/10 | 104/190 | 170 | 651 |
| **`C_hysteresis_aasm` (Primary)** | **0.75333** | 0.74535 | 0.76149 | 0.85182 | 8/10 | 93/190 | 187 | 874 |
| `C_smooth3_hysteresis` | 0.76035 | 0.78402 | 0.73807 | 0.85218 | 9/10 | 100/190 | **127** | 777 |
| `C_wake_hysteresis` | 0.76013 | 0.75764 | 0.76263 | **0.85756** | 9/10 | 93/190 | 180 | 804 |
| `C_logit_hysteresis` | 0.74790 | 0.74634 | 0.74946 | 0.85236 | 7/10 | 94/190 | 187 | 835 |

### LONO (`configs/lono_v1.json`, 10 folds, 2 calibration nights/fold)

| Candidate | Pooled F1 | Precision | Recall | AP | Nights > C | Short misses (≤5 s) | Unmatched FA runs | Overlap FP sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C_pointwise` (Control) | 0.78703 | 0.78738 | 0.78668 | 0.87830 | – | 85/190 | 190 | 741 |
| `C_wake_mask` | 0.78077 | 0.76631 | 0.79580 | **0.88379** | **8/10** | **81/190** | 204 | 813 |
| `C_smooth3` | 0.78727 | 0.78673 | 0.78782 | 0.87718 | 5/10 | 93/190 | 155 | 804 |
| `C_aasm_morph` | 0.78601 | 0.79085 | 0.78124 | 0.87830 | 4/10 | 102/190 | 140 | **740** |
| **`C_hysteresis_aasm` (Primary)** | **0.78835** | 0.77682 | 0.80023 | 0.87830 | 6/10 | 102/190 | 135 | 877 |
| `C_smooth3_hysteresis` | 0.77989 | 0.76779 | 0.79238 | 0.87718 | 4/10 | 104/190 | 144 | 915 |
| `C_wake_hysteresis` | 0.78427 | 0.75849 | 0.81187 | **0.88379** | 6/10 | 93/190 | 157 | 928 |
| `C_logit_hysteresis` | 0.77938 | 0.78468 | 0.77415 | 0.88255 | 3/10 | 108/190 | **128** | 804 |

---

## 2. Key Findings and Failure Mechanisms

1. **Primary `C_hysteresis_aasm` improves V1 strongly (`+0.02557`, 8/10 nights) and cuts false-alarm runs by 26–29%, but fails the LONO consistency gate (`+0.00132`, 6/10 nights).**
   - While V1 pooled F1 rose from `0.72776` to `0.75333` (and `0.76035` with 3 s smoothing), LONO pooled F1 rose by only `+0.00132` (`0.78703` → `0.78835`, 6/10 nights improved; regressions on nights 3 `-0.0240`, 7 `-0.0158`, and 8 `-0.0219`).
   - Two opposing effects explain the flat LONO pooled F1: (a) enforcing `min_dur = 3` s and hysteresis cut unmatched false-alarm runs from `190` to `135` (`-29%`), **but** (b) `min_dur = 3` s discarded 1–2 s threshold crossings of real 3–5 s arousals (raising LONO short misses from `85/190` to `102/190`) and lower grow thresholds (`t_low = alpha * t_high`) added `+136` over-predicted boundary seconds inside overlapping runs (`741` → `877`).
   - Per-night LONO deltas (`C_hysteresis_aasm` minus `C_pointwise`, nights 0–9): `[+0.0273, +0.0035, -0.0020, -0.0240, +0.0055, +0.0101, +0.0009, -0.0158, -0.0219, +0.0027]`.

2. **Wake-stage masking improves threshold-free Average Precision on both protocols (`+0.00574` V1, `+0.00549` LONO) and improves 8/10 LONO nights, but pre-grid zeroing distorts the 201-quantile calibration grid.**
   - Every fold's fit nights had exactly `0` positive arousal seconds during annotated Wake (hypnogram stage `'0'`).
   - Setting Wake probabilities to `0.0` before computing the 201-quantile threshold grid improved AP on both V1 (`0.85182` → `0.85756`) and LONO (`0.87830` → `0.88379`), and improved 8/10 nights under LONO (`[+0.0004, +0.0069, -0.0005, -0.0892, +0.0039, +0.0463, +0.0051, +0.0026, +0.0015, +0.0021]`), with LONO short misses dropping `85/190` → `81/190`.
   - However, because ~20% of seconds are Wake, zeroing them before `np.quantile(score, np.linspace(0, 1, 201))` collapses ~40 quantile grid points onto `0.0`, coarsening the upper-tail grid and causing a `-0.0892` threshold jump on LONO night 3 (pulling pooled LONO F1 down to `0.78077`).

3. **Neural-only log-odds averaging (`C_logit_hysteresis`) improves LONO AP (`0.87830` → `0.88255`) but hurts thresholded F1 (`0.77938`) under hysteresis + `min_dur = 3`.**

---

## 3. Audit, Provenance, and Decision

- **Independent audit (`reports/neural_decoding/audit.json`):** `PASS` (`max_metric_diff = 0.00e+00`, runtime `178.75 s`). Verified all 16 prediction CSVs (281,520 seconds each), exact raw targets, fold assignments, exact Candidate C reproduction on V1 and LONO, independent calibration-only threshold/alpha replay on every fold, zero fit-night wake positives, and all 5 synthetic unit tests (`smooth3`, `aasm_morph`, `hysteresis`, `wake_mask`, `zero_heldout_leakage`).
- **Runtime & resources:** `199.03 s` evaluation + `178.75 s` audit, strictly 2 CPU threads (`OMP_NUM_THREADS=2`), zero GPU usage, zero fit warnings. Full per-second prediction CSVs remain git-ignored in `artifacts/neural_decoding/`.
- **Decision:** **Not promoted; ZERO Kaggle submissions.** Candidate C (`0.75953` public F1) remains the public reference. Live Kaggle verification was blocked (`kaggle` CLI absent, `~/.kaggle/` absent, leaderboard HTTP 404, submissions API HTTP 401); current rank, submission history, quota, and reset remain unverified.
- **Next hypothesis (untested):** Preregister (1) **post-threshold** Wake masking (or non-Wake quantile grid) so Wake gating retains its `+0.0055` AP gain without coarsening the calibration grid, and (2) **BCE + Soft-Dice loss** or boundary-aware neural training on `enriched_v1` (via HubIA DGX) to directly sharpen arousal boundaries and reduce the 741 over-predicted overlap seconds without sacrificing ≤5 s short events.
