# Approach 48 plan: the pretrained sleep model reads more of our channels

**Preregistered 2026-12-26 10:12 CET, before any score of these models.** Approach 45 scores with 5 seeds were known.

**Question.** OSF-Base has only two EEG inputs, so Approach 45 ignored F3, O1 and O2 (they were only random substitutes in training). Does a second pass with F3-M2 and O2-M1 (O1-M2 at random during training) in those two inputs add information?

**Method.** Same weights, folds, seeds, loss, learning rate and epochs as Approach 45. The two passes share the transformer; their outputs are joined before the TCN head. `osf4_frozen_fuse`: weights frozen. `osf4_ft_fuse`: whole model fine-tuned. Both also read our 246 measurements.

**Reference.** Approach 45 mix (75% Approach 43 mix, 25% OSF), 5 seeds: V1 0.82154, LONO 0.84135, LONO AP 0.92657.

**Primary.** Same mix, with half of the 25% OSF share given to `osf4_ft_fuse`. **Success rule:** LONO F1 at least +0.005, V1 F1 not lower, LONO AP higher, at least 6 of 10 LONO nights better, worst night no lower than -0.02. Secondary, not used for the gate: `osf4_ft_fuse` alone against `osf_ft_fuse` alone (LONO 0.82774, AP 0.91922), frozen heads, and exact thresholds.
