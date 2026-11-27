# Reproduce the Beacon DINOv2 comparison

Use the unchanged original Beacon dataset, local DINOv2-small revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`, and `configs/cv.json`. The three image rows, in order, are C4–M1, O2–M1 and EMG (indices 1, 7 and 10). The model sees three colorized rows from frequencies 1 to 34.5 Hz. The figure shows the first channel with its own interpretable color scale. The models use a fixed color mapping throughout.

The scripts reuse these previously validated experiment branches. Prepare the dependencies at these revisions in adjacent worktrees and generate the ignored caches using each branch's experiment instructions.

- `temporal-queue` at `192b5ffc1aa96787a021a4aba261a89fc9a3d8bf` provides DINO proposal utilities and queue predictions.
- `channel-montage` at `dbf3fd16915d0b504a638d7a07e33c3716c39767` provides U-Net predictions.
- `research-recovery` at `3b48d4bac00c227c517dc1130eda5b82add6c1eb` provides the strong reference and interval decoder.
- `arousal-morphology` at `0cd33d80de363509df154f344954e6285399e378` provides full-night spectral caches.
- `spectral-contrasts` at `ef20d18356f519d0a325a8253b26d5c53b418fcc` provides the historical contrast blend and associated spectral features.

The training and profiling environment was the Apple M1 Pro with Python 3.12.12, PyTorch 2.15.0 (MPS), Transformers 4.57.6, NumPy 2.5.5, SciPy 1.18.1, pandas 2.3.3, scikit-learn 1.8.0, Pillow 13.0.0 and Matplotlib 3.11.2. The strong-reference replay and prediction audit used Python 3.10.11, PyTorch 2.14.1, NumPy 2.2.6, SciPy 1.13.1, pandas 2.3.3 and scikit-learn 1.7.2. The recorded timings measure the local hardware and are separate from data acquisition.

```sh
export HF_HUB_OFFLINE=1
export PYTHONPATH=src:../temporal-queue/experiments:../channel-montage/experiments:../research-recovery/experiments
data="../../beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data"
contrast=../spectral-contrasts/reports/spectral_contrasts/cache
psd=../arousal-morphology/artifacts/arousal_morphology
queue=../temporal-queue/artifacts/temporal_queue
channel=../channel-montage/artifacts/channel_montage
out=artifacts/dino_adaptation

"$DINO_PYTHON" experiments/dino_adaptation.py --data "$data" --contrast "$contrast" --psd "$psd" --out "$out"
"$DINO_PYTHON" experiments/dino_adaptation.py --data "$data" --contrast "$contrast" --psd "$psd" --out "$out" --ablations
"$DINO_PYTHON" experiments/dino_adaptation.py --data "$data" --contrast "$contrast" --psd "$psd" --out "$out" --views smooth
"$DINO_PYTHON" experiments/dino_adaptation.py --data "$data" --contrast "$contrast" --psd "$psd" --out "$out" --extended-lora
"$DINO_PYTHON" experiments/dino_dense.py --data "$data" --contrast "$contrast" --psd "$psd" --out "$out"
"$DINO_PYTHON" experiments/dino_stream.py --data "$data" --contrast "$contrast" --psd "$psd" --queue "$queue" --out "$out"
"$DINO_PYTHON" experiments/dino_benchmark.py --data "$data" --out "$out"
"$PROJECT_PYTHON" experiments/dino_compare.py --data "$data" --contrast "$contrast" --psd "$psd" --queue "$queue" --channel "$channel" --out "$out" --edge-check \
  dino_past_frozen dino_past_lora dino_past_full dino_past_numeric dino_past_vision dino_raw_frozen \
  dino_robust_frozen dino_robust_lora dino_robust_lora_e12 dino_dense_frozen dino_dense_lora dino_smooth_frozen \
  dino_smooth_lora dino_ensemble_numeric dino_ensemble_smooth
"$PROJECT_PYTHON" experiments/dino_audit.py --out "$out" --targets "$data/targets_train.csv" --report reports/dino_adaptation/summary.json
```

Set `DINO_PYTHON` and `PROJECT_PYTHON` to the appropriate environment executables. Scoring uses every validation second and the original calibration rules. Each run stores local per-second predictions and group metrics. The replay's 0.5 decision cutoff is applied after the hysteresis decoder, whose raw per-fold cutoffs are in the JSON.
