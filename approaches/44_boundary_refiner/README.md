# Approach 44: a second pass that corrects event starts and ends

- **Date:** 2026-12-25. **Branch:** `experiment/2026-12-25-boundary-refiner`. Idea by Fabian.
- **Tested:** once an event is detected, a model fine-tuned only on this task moves its start and end, in one or two passes.
- **Validation:** V1, LONO, CV10; 5 seeds, 115 runs (HubIA A100 and Colab T4).
- **Score:** V1 F1 0.80858, LONO F1 0.82938, LONO AP 0.91935. The first pass alone (Approach 43 mix) has 0.80968, 0.82979 and 0.91740.
- **Decision:** dropped, the gate fails. Nothing queued for Kaggle.
- **Scripts:** [boundary_base.py](https://github.com/Farfire/beacon-arousal-detection/blob/experiment/2026-12-25-boundary-refiner/experiments/boundary_base.py), [boundary_train.py](https://github.com/Farfire/beacon-arousal-detection/blob/experiment/2026-12-25-boundary-refiner/experiments/boundary_train.py), [boundary_eval.py](https://github.com/Farfire/beacon-arousal-detection/blob/experiment/2026-12-25-boundary-refiner/experiments/boundary_eval.py), [boundary_audit.py](https://github.com/Farfire/beacon-arousal-detection/blob/experiment/2026-12-25-boundary-refiner/experiments/boundary_audit.py).
- **Reports:** [plan](../../reports/boundary_refiner/PLAN.md), [results](../../reports/boundary_refiner/RESULTS.md), [audit](../../reports/boundary_refiner/audit.json).
