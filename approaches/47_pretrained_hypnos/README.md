# Approach 47: a second pretrained sleep model (Hypnos)

- **Date:** 2026-12-26. **Branch:** `experiment/2026-12-26-osf-pretrained`.
- **Tested:** [Hypnos](https://github.com/joncarter1/hypnos) (MIT licence, source commit 6097765) gives one vector per second and per channel; the same small heads as Approach 45 learn arousals from its frozen vectors. They replace half of the 25% share of the frozen OSF heads.
- **Validation:** V1 and LONO, 5 seeds. CV10 was still running at the end of the night (job 14379).
- **Score:** V1 F1 0.82125, LONO F1 0.83986, LONO AP 0.92704, against 0.81976, 0.83860 and 0.92333 with frozen OSF heads only. 8 of 10 LONO nights better, worst -0.004.
- **Decision:** the success rule (LONO F1 at least +0.005) fails, not promoted. The ranking gain is real but small. Fine-tuning Hypnos is untested.
- **Scripts:** [hypnos_features.py](https://github.com/Farfire/beacon-arousal-detection/blob/experiment/2026-12-26-osf-pretrained/experiments/osf/hypnos_features.py), [osf_train.py](https://github.com/Farfire/beacon-arousal-detection/blob/experiment/2026-12-26-osf-pretrained/experiments/osf/osf_train.py), [osf_eval.py](https://github.com/Farfire/beacon-arousal-detection/blob/experiment/2026-12-26-osf-pretrained/experiments/osf/osf_eval.py).
- **Reports:** [plan](https://github.com/Farfire/beacon-arousal-detection/blob/experiment/2026-12-26-osf-pretrained/reports/osf_pretrained/PLAN_47.md), [V1](https://github.com/Farfire/beacon-arousal-detection/blob/experiment/2026-12-26-osf-pretrained/reports/osf_pretrained/summary_a47_v1_s5.json), [LONO](https://github.com/Farfire/beacon-arousal-detection/blob/experiment/2026-12-26-osf-pretrained/reports/osf_pretrained/summary_a47_lono_s5.json).
