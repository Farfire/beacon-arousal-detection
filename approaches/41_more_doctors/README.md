# Approach 41: more model families on onset-contrast and 4 Hz inputs

- **Date:** 2026-12-25. **Branch:** `experiment/2026-12-25-more-doctors`.
- **Tested:** BiGRU, bottlenecked 1D U-Net and Conformer on `enriched_onset15`; TCN and BiGRU on new 4 Hz per-channel spectral features; 5 seeds each, averaged with the existing models.
- **Validation:** V1, LONO, and the new CV10 protocol (fit 9 nights, cross-fitted threshold, reported apart).
- **Score:** primary `A41_all` V1 F1 0.79582, LONO F1 0.80163, LONO AP 0.90673 (control 0.78565, 0.79669, 0.89590).
- **Decision:** narrowly fails its gate (LONO +0.00494, +0.005 required). Not promoted; queued for Kaggle.
- **Scripts:** `experiments/doctors_features.py`, `doctors_train.py`, `doctors_eval.py`, `doctors_stack.py`, `doctors_submit.py`, `doctors_audit.py`, `slurm/doctors.sbatch`.
- **Reports:** [plan](../../reports/more_doctors/PLAN.md), [results](../../reports/more_doctors/RESULTS.md), [audit](../../reports/more_doctors/audit.json).
