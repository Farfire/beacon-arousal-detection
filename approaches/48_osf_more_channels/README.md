# Approach 48: the pretrained sleep model reads more of our channels

- **Date:** 2026-12-26. **Branch:** `experiment/2026-12-26-osf-pretrained`. **Status:** finished, rule failed. CV10 was stopped early on Fabian's decision, because it could not change the result.
- **Tested:** OSF-Base has two EEG inputs, so Approach 45 left out F3, O1 and O2. A second pass puts F3 and O2 (or O1, at random in training) in those inputs, and the head reads both passes.
- **Validation:** V1 and LONO, 5 seeds; same folds and training settings as Approach 45. Primary: half of the 25% OSF share of the Approach 45 mix goes to the new fine-tuned model.

| Mix | V1 F1 | V1 AP | LONO F1 | LONO AP |
|---|---|---|---|---|
| Approach 45 (reference) | 0.82154 | 0.91470 | 0.84135 | 0.92657 |
| With Approach 48 (primary) | 0.82092 | 0.91445 | 0.84148 | 0.92745 |

| Success rule, all five needed | Result | |
|---|---|---|
| LONO F1 at least +0.005 | +0.0001 | fail |
| V1 F1 not lower | -0.0006 | fail |
| LONO AP higher | +0.0009 | pass |
| At least 6 of 10 LONO nights better | 7 | pass |
| Worst LONO night no lower than -0.02 | -0.008 | pass |

| Secondary: one model alone | V1 F1 | V1 AP | LONO F1 | LONO AP |
|---|---|---|---|---|
| Fine-tuned, Approach 45 channels | 0.80794 | 0.89534 | 0.82774 | 0.91922 |
| Fine-tuned, more channels | 0.80385 | 0.89445 | 0.83414 | 0.92150 |
| Frozen, Approach 45 channels | 0.78619 | 0.87442 | 0.79902 | 0.88942 |
| Frozen, more channels | 0.77676 | 0.88477 | 0.80621 | 0.89661 |

With exact thresholds the mix has V1 F1 0.81994 (reference 0.81978) and LONO F1 0.83922 (reference 0.83737).

- **Decision:** not promoted; Approach 45 stays the reference. Alone, the model gains on LONO but loses F1 on V1, and the mix does not move.
- **Runs:** the 65 fine-tuned fits ran on a Colab A100 (about 100 minutes, two at once); all have finite scores and source hash `84956271`. The 115 frozen fits ran on HubIA. Jobs 14382 and 14383 ran out of GPU memory; with fix [9141902](https://github.com/Farfire/beacon-arousal-detection/commit/9141902), job 14386 finished its first fine-tuned fit in 15 minutes using 6.7 of 9.7 GB. It was cancelled on 2026-12-26 at 18:17 with 15 of 50 fine-tuned CV10 fits finished (all of seed 0, half of seed 1), so there is no CV10 score. All finished results are kept on HubIA and on the Mac, where the archive also holds the Colab fits. The Colab fits have no scores for the test nights, so no Kaggle file can be built from them.
- **Scripts:** [osf_train.py](https://github.com/Farfire/beacon-arousal-detection/blob/experiment/2026-12-26-osf-pretrained/experiments/osf/osf_train.py) (`osf4_*` models), [osf_eval.py](https://github.com/Farfire/beacon-arousal-detection/blob/experiment/2026-12-26-osf-pretrained/experiments/osf/osf_eval.py) (`--a48`), [osf4_day.sbatch](https://github.com/Farfire/beacon-arousal-detection/blob/experiment/2026-12-26-osf-pretrained/slurm/osf4_day.sbatch), [START_a48.py](https://github.com/Farfire/beacon-arousal-detection/blob/experiment/2026-12-26-osf-pretrained/colab/START_a48.py).
- **Reports:** [plan](https://github.com/Farfire/beacon-arousal-detection/blob/experiment/2026-12-26-osf-pretrained/reports/osf_pretrained/PLAN_48.md), [V1 scores](https://github.com/Farfire/beacon-arousal-detection/blob/experiment/2026-12-26-osf-pretrained/reports/osf_pretrained/summary_a48_v1_s5.json), [LONO scores](https://github.com/Farfire/beacon-arousal-detection/blob/experiment/2026-12-26-osf-pretrained/reports/osf_pretrained/summary_a48_lono_s5.json).
