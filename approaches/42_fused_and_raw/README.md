# Approach 42: fused 4 Hz + 1 Hz models and a raw-waveform model

- **Date:** 2026-12-25. **Branch:** `experiment/2026-12-25-more-doctors`.
- **Tested:** models reading 4 Hz spectral and 1 Hz onset-contrast inputs together, whole-channel dropout, a 100 Hz waveform model, and (post hoc) an exact correction for the training loss weight.
- **Validation:** V1, LONO, CV10. **Score:** primary `A42_all` V1 0.79953, LONO 0.79998, LONO AP 0.91115. With the post hoc correction: V1 0.7882, LONO 0.8251.
- **Decision:** primary fails its gate; not promoted; four CSVs queued for Kaggle.
- **Scripts:** `experiments/doctors_raw.py`, `doctors_train.py`, `doctors_eval.py --a42`, `doctors_calgrid.py`, `doctors_submit.py`, `doctors_audit.py --a42`.
- **Reports:** [plan](../../reports/more_doctors/PLAN_42.md), [results](../../reports/more_doctors/RESULTS_42.md), [audit](../../reports/more_doctors/audit_42.json).
