# Approach 44 plan: a second pass that corrects the start and end of each detected event

Written before any Approach 44 score. Idea by Fabian (25 December 2026).

**Why.** In an early one-seed check, exact boundaries on already detected events would raise F1 from 0.816 to 0.904. That is a ceiling using the labels: part of it is disagreement a human scorer would also show.

**First pass (frozen).** `A43_plus|prior+temp|logit|plugin`, V1 0.80968, LONO 0.82979. Its choice of averaging was post hoc, so gains are measured against it, not against older controls.

**Second pass.**
1. Train a night-long detector on fit nights (4 Hz + 1 Hz inputs, channel dropout 0.15, usual recipe).
2. Fine-tune it on 128-second crops around labelled fit events (400 steps, 3e-4). It receives a wrong proposed event and outputs where the event starts and ends. Wrong proposals are simulated: 80% rounded Laplace shifts (scale 2 s, at most 8 s), 10% fragments, 10% one side 5 to 10 s too long. No first-pass score of a fit night is used, so nothing leaks.
3. Run it on each first-pass event, then once more on its own correction (two passes).

Arms: `tcn_ft`, `gru_ft`, `tcn_scratch` (no pretraining, 800 steps at 1e-3). 5 seeds, V1, LONO and CV10. V1 uses only events whose first and last seconds are among the 60,000 sampled seconds.

**Combination.** Within 8 s of a proposed event: `a * first-pass log-odds + b * second-pass log-odds + c`, fitted on calibration nights. Elsewhere the first pass is unchanged. Threshold: same expected-F1 rule on calibration nights. Wake masked at inference.

**Primary:** `soft_all_p1`: mean of `tcn_ft` and `gru_ft`, one pass.
**Secondary:** two passes; each arm alone; scratch; hard replacement by the most likely start and end; `local_only` (b = 0, shows what refitting alone gives).

**Gate:** LONO F1 at least +0.005 over the first pass, V1 F1 not lower, at least 6 of 10 LONO nights better, worst LONO night not below -0.02. Start and end errors in seconds are reported too.

**Kaggle.** Never used for a choice. A candidate within 5% of the best local score may be queued under the project's submission rule.

## Amendment, before any trained second-pass score

Testing the evaluator with fake correctors (one perfect, one useless) showed that refitting `a, b, c` on two calibration nights costs 0.021 LONO F1 on its own (`local_only` 0.80853). It would hide a small gain. New **primary: `mix_all_p1`**, with nothing fitted: near a proposed event, average the first-pass probability with (highest first-pass probability in that event) x (second-pass probability of being inside it). The fitted `soft_*` versions become secondary, as does the same mix in log-odds. The gate is unchanged. With perfect corrections, hard replacement gives LONO F1 0.916.
