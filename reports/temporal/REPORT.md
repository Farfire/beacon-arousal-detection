# Temporal neural experiments

Both fixed candidates completed all three original folds, with 60,000 sampled fit centers, full calibration/validation nights and calibration-only cutoffs. The network has 3,905 learned parameters, 46 grouped physiological/stage inputs and a causal 31-second window.

- conv46_causal31_e40: pooled F1 0.468083; device mps; epochs 40; fold F1 0.630, 0.674, 0.344.
- conv46_causal31_e12: pooled F1 0.522796; device cpu; epochs 12; fold F1 0.608, 0.626, 0.437.

The 40-epoch candidate performs worse despite longer training. These two runs differ in device as well as epoch count; do not attribute the entire difference solely to training duration. Both are exploratory comparisons, and neither improves on multiscale gradient boosting (F1 0.743295).

Primary-source pretrained feasibility is recorded separately. No pretrained checkpoint was downloaded or tested. Saved per-second outputs were independently checked against original labels and pooled metrics by the coordinating agent.
