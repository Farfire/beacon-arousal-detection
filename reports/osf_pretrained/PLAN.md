# Approach 45 plan: a model pretrained on other people's sleep (OSF-Base)

**Preregistered 2026-12-26 01:08 CET, before any score.** Public Kaggle scores of Approaches 41 to 43 were known; they choose nothing here.

**Question.** Does [OSF-Base](https://huggingface.co/yang-ai-lab/OSF-Base) (a 1-D vision transformer, 85 M parameters, MIT licence, [paper](https://arxiv.org/abs/2603.00190)) add information that our 17-model mix lacks? It was pretrained on five cohorts of the National Sleep Research Resource (SHHS, NCHSDB, WSC, CCSHS, CFS). The Dreem Open Dataset is not among its sources.

**Input.** 64 Hz, per-night z-score, clipped at 6, 30 s windows. We fill ECG, chin EMG, both EOG, C3-M2 and C4-M1; the six other channels are zeros, as in its training. Its patches last exactly 1 s, so it gives one output per second. The EOG reference in our data is not documented, so its match is uncertain.

| Name | What is trained |
|---|---|
| `osf_frozen_tcn` | TCN head on frozen outputs of layers 6 and 12, plus sleep stages |
| `osf_frozen_fuse` | same, plus our 246 onset-contrast measurements |
| `osf_ft_tcn` | whole model fine-tuned, small TCN head, plus sleep stages |
| `osf_ft_fuse` | same, plus the 246 measurements |
| `osf_scratch_tcn` | control: `osf_ft_tcn` without the pretrained weights (seed 0 only) |

Loss weight sqrt(neg/pos), V1 mask, folds and seeds as in Approaches 41 to 43. Up to three fine-tuning settings may be compared on **calibration-night AP of V1 only**, seed 0.

**Reference.** `A43_plus`, prior+temp, log-odds average, plug-in threshold: V1 0.80968, LONO 0.82979, LONO AP 0.91740.

**Primary.** `A45_mix` = 0.75 `A43_plus` + 0.25 OSF (equal parts of the four trained variants), same calibration and threshold, Wake mask, 5 seeds.

**Success rule.** LONO F1 at least +0.005, V1 F1 not lower, LONO AP higher, at least 6 of 10 LONO nights better, worst night no lower than -0.02. Secondary, reported but not used for the gate: OSF share 0.5, each variant alone and at 0.25, the probability average without temperature. Two runs without a gain close the bet.

**Addendum, 2026-12-26 01:27 CET, before any validation score.** Calibration-night AP on V1, seed 0, folds 0/1/2: learning rate 5e-5 with 10 epochs 0.942/0.932/0.880; 2e-4 with 10 epochs 0.925/0.909/0.835; 2e-4 with 20 epochs 0.924/0.914/stopped. The first setting is used everywhere. Frozen heads were also probed at 4, 8 and 16 epochs; they keep the usual 32 (16 was similar, fewer was worse).

**Addendum 2, 2026-12-26 01:28 CET, still before any validation score of an OSF model.** The shared 201-step threshold grid is coarse: on the reference it picks 0.38 to 0.52 on LONO, while the exact expected-F1 optimum is 0.39 to 0.42 on every fold. With exact thresholds the reference changes from LONO 0.8298 to about 0.827 and from V1 0.8097 to about 0.810. The gate keeps the shared grid. The same comparison with exact thresholds is reported next to it.
