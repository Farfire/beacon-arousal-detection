# Approach 46: learn from the unlabelled nights

- **Date:** 2026-12-26. **Branch:** `experiment/2026-12-26-osf-pretrained`. **Status:** in progress, starts by itself after Approach 45 (jobs 14374, 14375, 14376).
- **Tested:** models of the same fold label the nights without labels with probabilities; fine-tuned OSF students train on them at half weight.
- **Validation:** V1, LONO, CV10; 5 seeds; no held-out label is used. No score yet.
- **Scripts:** [osf_teacher.py](https://github.com/Farfire/beacon-arousal-detection/blob/experiment/2026-12-26-osf-pretrained/experiments/osf/osf_teacher.py), [osf_train.py](https://github.com/Farfire/beacon-arousal-detection/blob/experiment/2026-12-26-osf-pretrained/experiments/osf/osf_train.py) with `--pseudo`, [osf_day.sbatch](https://github.com/Farfire/beacon-arousal-detection/blob/experiment/2026-12-26-osf-pretrained/slurm/osf_day.sbatch). **Report:** [plan](https://github.com/Farfire/beacon-arousal-detection/blob/experiment/2026-12-26-osf-pretrained/reports/osf_pretrained/PLAN_46.md).
