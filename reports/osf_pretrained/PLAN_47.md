# Approach 47 plan: a second pretrained sleep model (Hypnos)

**Preregistered 2026-12-26 02:20 CET, before any Hypnos score.** Seen before: the five-seed scores of the frozen OSF heads (Approach 45).

**Question.** Does a second pretrained model, built in a different way, add to the mix? [Hypnos](https://github.com/joncarter1/hypnos) (MIT licence, [paper](https://arxiv.org/abs/2606.09605), NeurIPS 2026) learned to predict the next second of sleep signals and gives one vector per second and per channel. It was pretrained on National Sleep Research Resource cohorts. Its authors used the Dreem Open Datasets only as an external test, with probes trained on other cohorts. Their demo notebook downloads that dataset, so we never run it.

**Members.** `hyp_frozen_tcn` and `hyp_frozen_fuse`: the same two heads, settings, seeds and folds as the frozen OSF heads, on six channels (C3, C4, two EOG, chin EMG, ECG) of 768 values each.

**Primary.** `A47_mix` = 0.75 `A43_plus` + 0.25 pretrained models (half frozen OSF heads, half Hypnos heads), compared with 0.75 `A43_plus` + 0.25 frozen OSF heads. **Success rule:** LONO F1 at least +0.005, V1 F1 not lower, LONO AP higher, at least 6 of 10 LONO nights better, worst night no lower than -0.02. Secondary: 0.5 `A43_plus` + 0.25 frozen OSF + 0.25 Hypnos, Hypnos alone, and each at 0.25.
