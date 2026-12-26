# Beacon sleep arousal detection

Kaggle: [Beacon Biosignals Arousal Detection Challenge 2026](https://www.kaggle.com/competitions/beacon-biosignals-arousal-detection-challenge-2026). Label every second of a full-night sleep recording as arousal (a brief shift towards wakefulness) or not. Data: 15 nights of 12-channel polysomnography at 250 Hz (8 EEG, 2 EOG, chin EMG, ECG) with expert sleep stages; 10 nights are labelled, 5 are the hidden test. Score: F1 of the arousal class over all seconds. Arousals are about 3% of seconds, so predicting "no arousal" scores 0.

**Best observed Kaggle public F1: 0.79292** (`A40_both_temp_plugin_infer_wake`, 25 December 2026). Best local development F1: **0.7987** V1 (DINOv2) / **0.82979** LONO (Approach 43).

## Approach

Gradient-boosted trees on per-second band-power and amplitude features, with whole-night normalisation, sleep stage and 5/15/30/60-second past and future context, then probability smoothing and a cutoff chosen on a calibration night. Later work adds temporal queues, a U-Net, and DINOv2 adapters on spectrograms. 30 approaches are logged, including many negative results.

Evaluation rules: whole nights are never split, fitting uses fit nights only, cutoffs use calibration nights only, and pooled F1 is computed over all validated seconds (never an average of fold scores). Local scores reuse the same 10 nights for model selection, so they are development scores, not unbiased test estimates.

## Results

| Approach | Dev F1 | Kaggle public | Status |
|---|---|---|---|
| [26 DINOv2 LoRA adapters](approaches/26_dino_adaptation/README.md) | 0.7987 | not submitted | exploratory best |
| [23 Queue + U-Net fusion](approaches/23_channel_montage/README.md) | 0.7841 | not submitted | exploratory |
| [22 Temporal queue](approaches/22_temporal_queue/README.md) | 0.7763 | not submitted | exploratory |
| [25 Nested search recovery](approaches/25_research_recovery/README.md) | 0.7738 | not submitted | exploratory |
| [31 Full-night neural ensemble + tree champion](approaches/31_fullnight_neural_ensemble/README.md) | C: 0.72776 (LONO 0.78703) | **0.75953** | C retained after standalone and duration-gate tests |
| [32 Isolated-spike suppression for TCN ensemble](https://github.com/Farfire/beacon-arousal-detection/blob/2c2d502/approaches/32_despiked_tcn_candidate/README.md) | 0.72912 V1 / 0.78690 LONO | not uploaded | Exploratory; no reliable F1 gain; final-fit CSV blocked |
| [33 Structured decoding on Candidate C](approaches/33_neural_structured_decoding/README.md) | 0.75333 V1 / 0.78835 LONO | not submitted | Dropped (LONO +0.0013, 6/10 nights; wake AP +0.0055) |
| [34 Post-threshold Wake gating & calibration grid](approaches/34_wake_postmask_calibration/README.md) | 0.73348 V1 / 0.78356 LONO (exact PR 0.79140) | not submitted | Dropped (masked calibration shifted fold-3 threshold) |
| [35 Zero-recalibration inference-only Wake masking](approaches/35_infer_wake_mask/README.md) | 0.73348 V1 / 0.79443 LONO (exact PR + wake 0.79848) | not submitted | Exploratory lead (0/10 regressed; Kaggle blocked) |
| [36 Calibration-only neural score fusion & smoothing](approaches/36_neural_score_fusion/README.md) | 0.73144 V1 / 0.79336 LONO (AP 0.88901; temp+s3 0.79647) | not submitted | Dropped (primary F1 gate failed; Kaggle & DGX blocked) |
| [37 Masked BCE + Soft-Dice full-night neural](approaches/37_bce_dice_neural/README.md) | 0.74353 V1 / 0.79372 LONO (TCN short miss 60/190) | not submitted | Dropped (primary LONO gate failed; U-Net AP -0.032) |
| [38 Explicit 15 s onset-contrast full-night neural](approaches/38_onset_contrast_neural/README.md) | 0.76347 V1 / 0.80195 LONO (diag 0.76954 / 0.80575; TCN 0.79414) | not submitted | Strong exploratory lead (>0.80 LONO; Kaggle blocked) |
| [39 5-seed TCN-only onset-contrast & multi-window](approaches/39_tcn_onset_5seed/README.md) | 0.74877 V1 / 0.80002 LONO (both-onset 0.76519 / 0.80225; TCN AP 0.89194) | not submitted | Strong exploratory lead (5-seed TCN +0.0205 LONO, 8/10 nights; Kaggle blocked) |
| [40 Calibration threshold stabilization & temperature fusion](approaches/40_calib_stabilization/README.md) | 0.78565 V1 / 0.79669 LONO (both_temp_plugin; plateau99 0.80209; AP 0.89590) | **0.79292** | **New public best (+0.03339 over Candidate C)** |
| [41 More model families, 4 Hz inputs](approaches/41_more_doctors/README.md) | 0.79582 V1 / 0.80163 LONO (AP 0.90673) | 0.80797 | Primary misses its LONO gate by 0.00006; not promoted |
| [42 Fused 4 Hz + 1 Hz models, raw waveforms](approaches/42_fused_and_raw/README.md) | 0.79953 V1 / 0.79998 LONO (AP 0.91115) | 0.83232 | Primary fails its gate; best ranking quality so far |
| [43 Channel dropout, loss-weight correction](approaches/43_channel_dropout/README.md) | **0.80968 V1 / 0.82979 LONO** (AP 0.91740) | **0.84543** | Best public score; partly post hoc; preregistered primary failed |
| [44 Second pass for event starts and ends](approaches/44_boundary_refiner/README.md) | 0.80858 V1 / 0.82938 LONO (AP 0.91935) | dropped | No gain over the Approach 43 mix |
| [45 Pretrained sleep model OSF-Base](approaches/45_pretrained_osf/README.md) | **0.82154 V1 / 0.84135 LONO** (AP 0.92657) | queued first | Kept; best local mix |
| [46 Learn from the unlabelled nights](approaches/46_unlabelled_nights/README.md) | no score yet | not submitted | In progress |
| [47 Pretrained sleep model Hypnos](approaches/47_pretrained_hypnos/README.md) | 0.82125 V1 / 0.83986 LONO (AP 0.92704) | not submitted | Gate failed, small ranking gain |
| [48 Pretrained model on more channels](approaches/48_osf_more_channels/README.md) | 0.82092 V1 / 0.84148 LONO (AP 0.92745) | not submitted | Gate failed, no gain over Approach 45 |
| [15 Spectral contrasts blend](approaches/15_spectral_contrasts/README.md) | 0.7558 | not submitted | dropped, inconsistent |
| [10 HGB + CatBoost ensemble](approaches/10_normalized_catboost_ensemble/README.md) | 0.7473 | 0.65459 | dropped |
| [05 Multiscale HGB](approaches/05_multiscale_hgb/README.md) | 0.7433 | 0.74500 | standalone tree backup |
| [29 Regularized BiTCN + temperature scaling](approaches/29_regularized_temporal/README.md) | 0.7404 | not submitted | dropped, below champion |
| [30 Fit-night-standardized logit blending](approaches/30_logit_blend/README.md) | 0.6965 | not submitted | dropped, below probability blends |
| [02 Stage + context HGB](approaches/02_references_supervised/README.md) | 0.5801 | 0.60577 | superseded |
| [01 Random Forest, 72 features](approaches/01_baseline_rf72/README.md) | n/a | 0.16500 | superseded |
| [27 Sampled-label duration prior](approaches/27_duration_prior/README.md) | not run | not submitted | awaiting frozen score banks |

Full table with every approach and the [extended research archive](HISTORY.md#extended-research-archive): [HISTORY.md](HISTORY.md). Dev F1 under protocol V1 ([`configs/cv.json`](configs/cv.json)); a few approaches use separate protocols and say so.

![Best F1 per approach family](docs/results.png)

## Reproduce

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
PYTHONPATH=src .venv/bin/python experiments/references.py
.venv/bin/python experiments/supervised.py
```

The competition data is not in this repository. Download it from Kaggle into the folder `beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data/` (git-ignored), then run `baseline/train_baseline.py` once to build the 72-feature caches. Code for the later approaches lives on `experiment/*` branches, linked from each approach README; `main` holds the shared evaluation, aggregate results and documentation. Every script limits itself to two CPU threads.

## Layout

- `approaches/NN_<name>/README.md`: one folder per approach, chronological.
- `HISTORY.md`: index of every approach and untested idea.
- `AGENTS.md`, `RULES.md`: experiment and maintenance rules.
- `configs/cv.json`: fixed folds. `src/beacon/`: evaluation and metrics. `experiments/`: scripts on main. `tests/`: evaluation-integrity checks.
- `reports/`: results, audits, [FINDINGS.md](reports/FINDINGS.md), and `research_index.json` (machine-readable registry).
- `baseline/`: first baseline. `logs/`: progress and submission logs.
