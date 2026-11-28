# Extended research results and archive status

**Observed 26–28 November 2026.** This report summarizes the small aggregate records from ignored `artifacts/extended_research/` outputs. Per-second predictions, feature caches, model weights, and external recordings remain local and are not included in this branch.

## Completed exploratory analyses

- The frozen queue reference reproduced pooled validation F1 **0.784055** (precision 0.808857, recall 0.760729) across the original ten labeled nights. This is a development reference, not an independent test estimate.
- The decoder sweep's highest pooled F1 was **0.792536** for queue-plus-U-Net with hysteresis exit 0.5 logits below entry. This was the best among 18 decoder/model combinations evaluated on the same ten development nights; treat it as post-selected and exploratory, not as a promoted result.
- The learned spectrogram model's best standalone pooled F1 was **0.769115** (hybrid view, width 64, binary cross-entropy). Its best fixed blend with the temporal queue reached **0.782896**, below the 0.784055 reference.
- The cross-fitted difficulty-weighting sweep's best standalone score was **0.762854**; its best fixed queue blend was **0.783743**, also below the reference.
- A calibration-transfer diagnostic found median per-record F1 ranges of **0.023035** for queue-third cutoffs and **0.034732** for queue-plus-U-Net plain cutoffs. The diagnostic is descriptive and is not a model-selection result.
- The separate PhysioNet transfer pilot's best pooled F1 was **0.033541** (two-channel normalized variant, among six compact variants). This uses another cohort, annotations, and recording setup; it is not comparable to Beacon validation. See [external data protocol](EXTERNAL_DATA.md).

Aggregate values above were read from saved JSON records including `reference_queue_thirds.json`, `decoders_queue_unet.json`, `tf_*_single.json`, `tf_*_blend.json`, `weighted_*.json`, `calibration_transfer.json`, and `external_summary.json`. These files remain in the ignored local artifact directory; this report preserves only aggregate facts needed for interpretation.

## Incomplete work and corrections to the plan

- The nested search plan specified **32 configurations per fold across HGB, CatBoost, LightGBM, and XGBoost**. The saved grid has only **16 configurations per fold for three folds**, all HGB or CatBoost. No LightGBM or XGBoost grid outputs or final outer-fold selection/validation summary were saved. The nested search is partial; its inner scores are not final validation evidence.
- The whole-night split-rotation supervisor recorded **40 of 46 planned jobs as `exit_1`**, with `complete: false`; six jobs have no recorded result. No completed rotation summary exists. Do not report the planned rotation comparison as completed.
- No experiment from this bundle was promoted. Its scores reuse the same ten Beacon development nights, and several results were selected from multiple candidate policies.

## Reproduction dependencies

The scripts import shared helpers that are published on separate experiment branches: `experiment/2026-11-26-temporal-queue` at `192b5ffc1aa96787a021a4aba261a89fc9a3d8bf` supplies `temporal_queue.py` and `queue_fusion.py`; `experiment/2026-11-26-channel-montage` at `dbf3fd16915d0b504a638d7a07e33c3716c39767` supplies `channel_fusion.py`, `channel_montage.py`, and `channel_unet.py`. Those helpers are not in `main`, so the archived scripts require those exact companion revisions (or compatible replacements) to run.

The local ignored artifact directory contains **728 files totaling about 3.5 GB**, including external `.mat` recordings, derived caches, predictions, weights, compiled code, logs, and aggregate JSON. It is intentionally excluded from Git. No credentials or secret values were found in the source/config/report files archived here.
