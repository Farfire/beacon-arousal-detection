# Approach 46 plan: learn from the unlabelled nights

**Preregistered 2026-12-26, before any validation score of Approach 45 or 46.**

**Question.** Do nights without labels improve the fine-tuned OSF model? In each fold, a teacher labels every night outside the fit nights (calibration, validation and the five test nights) with probabilities. A student then trains on the labelled fit nights plus those nights at half weight.

**No label leaves its night.** The teacher is made only of models trained on the same fold's fit nights: half OSF models, half our own (loss weight undone, log-odds averaged). No calibration or validation label is read. The student does see the validation night's signals, as it will for the test nights, so its scores apply only to nights available before training.

**Students.** `osf_ft_tcn` and `osf_ft_fuse`, same settings, 5 seeds, V1, LONO, then CV10.

**Primary.** `A46_mix`: the `A45_mix` in which the two fine-tuned members are replaced by their students. **Success rule against `A45_mix`:** LONO F1 at least +0.005, V1 F1 not lower, LONO AP higher, at least 6 of 10 LONO nights better, worst night no lower than -0.02. Secondary: each student against its parent.
