# Approach 44 results: a second pass that corrects event starts and ends

**Conclusion: no useful gain. The gate fails and the idea is closed in this form.** Idea by Fabian. [Plan](PLAN.md) · [Audit](audit.json)

115 training runs (23 folds, 5 seeds, 3 arms each): seeds 0 to 3 on the HubIA A100, seed 4 on a Colab T4. Exploratory development scores.

| Protocol | First pass F1 | Primary `mix_all_p1` F1 | Change | First pass AP | Primary AP | Nights better | Worst night |
|---|---|---|---|---|---|---|---|
| V1 | 0.80968 | 0.80858 | -0.0011 | 0.90374 | 0.90349 | 4 of 10 | -0.0159 |
| LONO | 0.82979 | 0.82938 | -0.0004 | 0.91740 | 0.91935 | 3 of 10 | -0.0113 |
| CV10 | 0.82661 | 0.82679 | +0.0002 | 0.92130 | 0.92364 | 4 of 10 | -0.0157 |

**Gate:** LONO at least +0.005 (fails), V1 not lower (fails), 6 of 10 LONO nights better (fails), worst LONO night above -0.02 (passes).

**Timing on LONO.** Mean start error 0.68 to 0.66 s, exact starts 51% to 53%. Mean end error stays at 1.13 s, exact ends 37% to 36%.

**Secondary versions.** A second correction pass changes nothing (LONO 0.82925). The best LONO score among all versions is 0.83036 (`mix_tcn_scratch`), with V1 down to 0.80076. Replacing the event by the corrected one lowers LONO to 0.82253. Versions refitted on two calibration nights lose 0.013 to 0.021.

**What it suggests.** The fine-tuned corrector learns little about timing that the 17-model mix does not already know. It uses the same input features and the same few nights. Whether the remaining error is mostly disagreement between human scorers is a hypothesis, not tested.

**Checks.** With perfect corrections the same evaluator gives LONO 0.898, so it can detect a gain. On synthetic data the corrector removes 2 s errors. The F1 of the primary was recomputed with separate code: identical on the three protocols.

**Limits.** The first pass was partly chosen after seeing these nights. About 0.1% of simulated training proposals have a true edge outside the allowed window, which causes rare loss spikes. No Kaggle file was built, because no version beats the first pass clearly.

**Rerun.** `experiments/boundary_base.py`, `boundary_train.py`, `boundary_eval.py BASE RUN --seeds 5`, `boundary_audit.py BASE RUN`.
