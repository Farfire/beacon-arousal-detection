# Beacon DINOv2 and spectrogram results

Six-epoch rank-4 LoRA on median-subtracted spectrograms reached **0.79870** across all 281,520 seconds from ten Beacon development nights. The matched temporal reference scored **0.79254**. Eight nights improved, with the largest regression on night 1 at −0.02216 F1. The central 95% of paired resampling deltas was [0.00170, 0.01024]. Several variants were compared on these reused development nights. No competition fit, submission or champion registry change.

## What worked with the stronger offline detector

Every addition uses the same frozen temporal + U-Net reference and a fixed 0.35 weight on the added log odds. Thresholds come from calibration recordings. F1, precision and recall are computed over seconds. Short events last 5 seconds or less.

- **Temporal reference** · F1 0.79254, precision 81.46%, recall 77.16%, 1.65 false alerts/h, 102 short events missed.
- **Recent mean · frozen DINO + band features** · F1 0.79536, precision 81.88%, recall 77.33%, 1.56 false alerts/h, 99 short events missed.
- **Band features only** · F1 0.79500, precision 81.37%, recall 77.72%, 1.70 false alerts/h, 95 short events missed.
- **Recent mean · frozen DINO only** · F1 0.79346, precision 81.77%, recall 77.06%, 1.61 false alerts/h, 101 short events missed.
- **Recent mean · fine-tune final two blocks** · F1 0.79435, precision 81.38%, recall 77.58%, 1.80 false alerts/h, 92 short events missed.
- **Recent mean · rank-4 LoRA** · F1 0.79247, precision 81.59%, recall 77.04%, 1.66 false alerts/h, 95 short events missed.
- **Earlier median · frozen DINO + band features** · F1 0.79572, precision 82.01%, recall 77.28%, 1.51 false alerts/h, 101 short events missed.
- **Earlier median · rank-4 LoRA, 6 epochs** · F1 0.79870, precision 81.99%, recall 77.86%, 1.56 false alerts/h, 100 short events missed.
- **Raw log power · frozen DINO + band features** · F1 0.79462, precision 82.00%, recall 77.07%, 1.59 false alerts/h, 103 short events missed.
- **Recent mean · per-time-column frozen head** · F1 0.79614, precision 81.55%, recall 77.77%, 1.69 false alerts/h, 97 short events missed.
- **Recent mean · per-time-column LoRA** · F1 0.79399, precision 81.66%, recall 77.26%, 1.68 false alerts/h, 94 short events missed.
- **Earlier median + 3×3 filter · frozen DINO** · F1 0.79683, precision 81.17%, recall 78.25%, 1.69 false alerts/h, 95 short events missed.
- **Band features only · separate start/end margins** · F1 0.79336, precision 80.99%, recall 77.74%, 1.69 false alerts/h, 95 short events missed.
- **Earlier median · rank-4 LoRA, 12 epochs** · F1 0.79714, precision 82.00%, recall 77.55%, 1.50 false alerts/h, 100 short events missed.
- **Six-epoch median LoRA + band-only head** · F1 0.79645, precision 81.64%, recall 77.74%, 1.59 false alerts/h, 98 short events missed.
- **Six-epoch median LoRA + smoothed frozen head** · F1 0.79749, precision 81.55%, recall 78.02%, 1.59 false alerts/h, 100 short events missed.
- **Earlier median + 3×3 filter · rank-4 LoRA** · F1 0.79642, precision 81.70%, recall 77.68%, 1.57 false alerts/h, 99 short events missed.

The strongest detector's accuracy was 98.90%. Its three fold F1 values were 0.79180, 0.80065, 0.80782. Start/stop median absolute errors were 1 s and 1 s on matched events. It entirely missed 157 out of 868 events. The weaker historical contrast reference also benefited most from robust lora among these additions, reaching 0.76922.

DINOv2-small was initialized from the cached pretrained checkpoint. The head with frozen DINO and the shared numerical features trained 493 parameters. Rank-4 LoRA attached small trainable matrices to query/value projections in the final two transformer blocks, for 12,781 trainable parameters. Full fine-tuning of those same two blocks trained 3,551,725 parameters. The first ten blocks stayed frozen in every case. The earlier-median longer-training run was a follow-up after looking at the six-epoch development result.

The earlier F1 of 0.9003 was measured on 320 already-localized, balanced arousal/control windows. These full-night replays contain 2.81% positive seconds and candidates generated without annotation on validation nights. They more closely resemble the competition workload.

## Before and after background correction

The local figure compares raw log power, subtracting a recent mean, subtracting an earlier 25-second median, and adding a 3 by 3 time-frequency median filter. Three C4–M1 examples use marked starts and ends from night 0. The 3 by 3 filter reduces isolated red and blue speckles and can blur narrow changes. The matched frozen-head scores above determine whether it benefits detection. The underlying physiology and 16–35 Hz central EEG and chin findings are documented on the morphology branch.

The 3 by 3 filter added 0.00110 F1 to the frozen head and reduced LoRA's F1 by 0.00228. The twelve-epoch job reproduced exactly the first six training losses in every fold and finished 0.00156 below the six-epoch run on the full-night metric. Both fixed ensembles also trailed the six-epoch LoRA.

## Tesla-inspired past-only replay

Tesla’s 2019 disclosures described batch-one inference on dedicated hardware and storing intermediate results in on-chip memory to reduce transfers. Its 2021 AI Day presentation described reusing encoded camera frames in a temporal feature queue. These are historical implementation details. [Tesla chip paper](https://doi.org/10.1109/MM.2020.2975764) · [Tesla AI Day](https://www.youtube.com/watch?v=j0z4FweCy4M&t=3820s)

Beacon reused a rolling spectral buffer and a signal-only detector to trigger DINO on a 12-second trailing crop. An image starts influencing decisions only after its last sample arrives. On held-out recordings, vision ran on 7.28% of completed seconds and could influence 94.09% of positive seconds within the four-second influence window. The best streaming result was **0.53359 F1** (Trailing window · frozen head) versus **0.50555** for the stream without vision, with 19.57 false alerts/h.

The 49-second rolling spectral benchmark matched a full recomputation and took 0.156 ms median per second. The separate batch-one image benchmark on the Apple M1 Pro used 64 warmed examples. From samples available to a score, median compute was 29.61 ms and P95 39.73 ms. Median rendering was 4.00 ms and model execution 25.10 ms. Live acquisition adds a one-second collection interval. The centered offline image needs six future seconds, and the strong base also uses full-night features.

## Where F1 is being lost

- 1749 arousal seconds were missed. 870 came from events with zero overlap and 879 from incomplete coverage of events the detector reached. 100 of 190 events lasting five seconds or less were missed entirely.
- 1351 non-arousal seconds were marked positive. 700 were in alerts with zero event overlap and 651 were excess coverage in alerts that overlapped an event.
- At the current false-positive count, a local F1 of 0.86 would require adding 829 correct positive seconds. Perfectly removing isolated false positives would reach 0.837. These are label-based counterfactuals and provide targets for research.

Prioritize a high-recall proposal model and a separate onset/offset head trained directly on multichannel spectral and raw signal features. Keep a matched low-compute numerical control. Evaluate short-event coverage and event boundaries before spending more compute on a larger image model. Freeze finalists before checking additional independent nights.

See PLAN.md for the checklist, REPRODUCE.md for commands and environment, and summary.json for per-fold, per-night, and runtime results. Signal figures, checkpoints, cached image tokens and per-second predictions remain in the local ignored artifact directory.
