# Approach 48: the pretrained sleep model reads more of our channels

- **Date:** 2026-12-26. **Branch:** `experiment/2026-12-26-osf-pretrained`. **Status:** in progress. HubIA job 14382 (queued at 10:19, all seeds); Colab trains seeds 3 and 4 of the fine-tuned version on V1 and LONO if it gets a GPU.
- **Tested:** OSF-Base has two EEG inputs, so Approach 45 left out F3, O1 and O2. A second pass puts F3 and O2 (or O1) in those inputs, and the head reads both passes.
- **Validation:** V1, LONO, CV10; 5 seeds; same folds and training settings as Approach 45. No score yet.
- **Scripts:** [osf_train.py](https://github.com/Farfire/beacon-arousal-detection/blob/experiment/2026-12-26-osf-pretrained/experiments/osf/osf_train.py) (`osf4_*` models), [osf4_day.sbatch](https://github.com/Farfire/beacon-arousal-detection/blob/experiment/2026-12-26-osf-pretrained/slurm/osf4_day.sbatch), [START_a48.py](https://github.com/Farfire/beacon-arousal-detection/blob/experiment/2026-12-26-osf-pretrained/colab/START_a48.py). **Report:** [plan](https://github.com/Farfire/beacon-arousal-detection/blob/experiment/2026-12-26-osf-pretrained/reports/osf_pretrained/PLAN_48.md).
