# Temporal branch progress

- 2026-11-14: isolated worktree on experiment/2026-11-14-temporal; preserved raw data/cache symlinks as local-only resources.
- Coordinated pip sequencing with CatBoost agent; installed official PyPI torch2.14.1 after CatBoost finished.
- Implemented genuinely supervised causal Conv1D, not reconstruction anomaly detection. Input46 grouped per-second measurements/stages, receptive field31seconds, train60,000 uniformly sampled centers per fold.
- First bounded run:12epochs, all3standard folds,2CPU threads. No early stopping, outer-night checkpoint selection or Kaggle upload.
- Researched original DeepSleep, DeepSleep2 and U-Sleep primary sources; documented missing channels, rate/montage differences, task differences, licenses and overlap uncertainty. No checkpoints/data downloaded.
