# Approach 43: channel dropout and loss-weight correction

- **Date:** 2026-12-25. **Branch:** `experiment/2026-12-25-more-doctors`.
- **Tested:** hiding whole channels during training for the four strongest model types, and undoing the training loss weight before temperature scaling.
- **Validation:** V1, LONO, CV10.
- **Score:** 17-model mix `A43_plus`, log-odds average: V1 F1 0.80968, LONO F1 0.82979, LONO AP 0.91740 (control 0.78565, 0.79669, 0.89590). The preregistered primary fails (LONO 0.74214).
- **Decision:** best local candidate; first in the Kaggle queue. Partly post hoc, so not promoted before a Kaggle check.
- **Scripts:** `experiments/doctors_train.py`, `doctors_eval.py --a43`, `doctors_calgrid.py --a43`, `doctors_submit.py`, `doctors_audit.py --a43`, `doctors_recheck.py`.
- **Reports:** [plan](../../reports/more_doctors/PLAN_43.md), [results](../../reports/more_doctors/RESULTS_43.md), [audit](../../reports/more_doctors/audit_43.json), [recheck](../../reports/more_doctors/recheck_43.json).
