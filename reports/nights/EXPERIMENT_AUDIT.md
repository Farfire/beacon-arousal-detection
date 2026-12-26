# Critical review of every approach

Kept by the strategist, first written on 2026-12-26. For each approach: was the test fair, and is it worth another try? "Mix" means the current best mix (Approach 45, LONO F1 0.84135). LONO holds out one night at a time; V1 is the older three-fold split. Scores are development scores on the same 10 nights.

**Basis:** "code" means the code or result files were read or rescored on the date given; "report" means the approach's own report was trusted.

**Weaknesses that repeat**
- **Approaches 02 to 30 were judged on V1 only, mostly with one seed.** V1 trains on 5 or 6 nights, 60,000 sampled seconds, with one calibration night. Its seed noise alone reaches 0.02 F1.
- **Many ideas were judged alone, or at a 50% share.** Few were tried at a small share of a strong mix.
- **Fine-tuning settings of the pretrained model were barely swept:** three settings, one seed, none below the chosen learning rate.

## Rechecked tonight (2026-12-26)

| Row | Question | Result |
|---|---|---|
| 05, 06, 10 (trees) | Do the old trees help today's mix at a small share? | No. LONO F1 0.8374 falls to 0.8362 at 10% and 0.8341 at 20%. V1 rises by only 0.002. Closed. |
| 27 (duration prior, never run) | Does knowing how long arousals last sharpen the mix? | No. Six versions, LONO F1 0.727 to 0.827 against 0.8374. Even with the best possible threshold none beats the mix (0.8389 at most, against 0.8393). Closed. |
| 45 (OSF fine-tuning) | Were the settings and the share explored? | Share: yes, flat from 25% to 60% (LONO 0.8388 to 0.8397 with the two fine-tuned models). Settings: no, see row 45. |

Exact thresholds are used in this table, so the mix has 0.8374 instead of 0.84135. [Scripts](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-12-26-osf-pretrained/experiments/plan_checks).

## All approaches

| # | What was tested | Was the test fair? | New try? | Basis |
|---|---|---|---|---|
| 01 | Random Forest, 72 signal statistics | No: threshold chosen on its own validation nights, no sleep stages or context | No, replaced | report |
| 02 | Gradient-boosted trees with stages and context | Partly: one seed, V1 only | No, replaced | report |
| 03 | Wavelet and spectral context | Partly: tested on a weak early model | No: 4 Hz spectral inputs (41) cover it | report |
| 04 | Autoencoder and DBSCAN anomaly detection | Yes for the idea; labels are far more useful | No | report |
| 05 | Multiscale trees, 502 inputs | Yes; now also tested inside the mix | No: lowers the mix | code, 2026-12-26 |
| 06 | CatBoost on 72 inputs | Partly: weak inputs, later fixed in 10 | No | code, 2026-12-26 (as 10) |
| 07 | Small causal convolution network | No: past only, 31 s, one seed, two training lengths | No: the later networks fixed all of this | report |
| 08 | Haar wavelets added to the trees | Partly: one seed, V1 | No | report |
| 09 | Minimum duration of 3 s after smoothing | Partly: one size, on trees only | No: 33 and 27 give the same answer on better models | code, 2026-12-26 |
| 10 | CatBoost and trees, equal shares | Partly: chosen on V1 by +0.004, which is noise | No: lowers the mix | code, 2026-12-26 |
| 11 | All seconds instead of 60,000 | Partly: one seed; repeated in 31 with the same answer for trees | No for trees. V1 still limits the networks this way, so trust LONO first | report |
| 12 | Two calibration nights | No: the threshold grid changed too; 13 corrected it | No | report |
| 13 | Other pairs of calibration nights | Yes | No | report |
| 14 | Longer spectral windows | Partly: V1, one seed; best version rejected for one night | No: pretrained and 4 Hz models read this | report |
| 15 | Change against the last 30 s, for trees | Partly: V1, one seed. The idea later worked in networks (38) | Done in 38 to 43 | report |
| 16 | Agreement between EEG channels | Partly: V1, one seed | Low: channel dropout (43) and more channels (48) cover it | report |
| 17 | Mastoid-referenced channels only | Partly: 8 of 10 nights better, but +0.003 | No | report |
| 18 | 30 to 45 Hz slope | Yes: the signal is cut there | No | report |
| 19 | Origin of the recordings | Yes, information only | No | report |
| 20 | Peaks and background of the spectrum | Yes: fits are unstable | No | report |
| 21 | What arousals look like | Yes, analysis | Its facts are reused | report |
| 22 | Temporal queue network, with start and end outputs | **No:** V1 only, never in the neural mix. Start and end outputs gave +0.006 on a weak model and were never isolated again | **Yes:** start and end outputs on the pretrained model (Approach 50, tonight) | code, 2026-12-26 |
| 23 | Channel removal and U-Net fusion | Partly: many variants on V1, gains of 0.0001 to 0.02 | Low: dropping the second eye channel helped the trees but not their blend | report |
| 24 | Our trees on PhysioNet nights | No: 2 or 3 channels, breathing-related arousals only | No: pretrained models use outside data better | report |
| 25 | Nested search over trees | Partly: 16 of 32 planned settings per fold | No | report |
| 26 | DINOv2 on spectrogram images | **No:** V1 only, one seed, 17 variants compared, never tested on LONO or in the neural mix | Maybe: a different view of the signal, but +0.006 over its base. After the sleep models | code partly read, 2026-12-26 |
| 27 | Duration prior | Was never run; run tonight on the mix | No | code, 2026-12-26 |
| 28 | Two-directional networks on 502 inputs | No: loss weight of 35 and 25 epochs saturated the outputs | No: 31 fixed it | report |
| 29 | Same, strongly regularised | Partly: several settings changed at once, V1, one seed | No | report |
| 30 | Averaging standardised log-odds | Partly: standardised on fit nights, where networks are overconfident | No: 43 averages log-odds correctly | report |
| 31 | Full-night networks (GRU, TCN, U-Net) | Yes: two protocols, 2 then 5 seeds | Base of today's mix | report |
| 32 | Removing isolated spikes, 90 inputs | Yes: 2 seeds, no clear gain | No | report |
| 33 | Hysteresis and scoring rules after the network | Partly: on an old model whose threshold was unstable | No: 27 shows decoding adds nothing to the mix | report |
| 34 | Wake mask before choosing the threshold | Yes: showed why it fails | No | report |
| 35 | Wake mask at the end only | Yes | Kept in the mix | report |
| 36 | Temperature and smoothing | Yes | Temperature kept; 3 s smoothing of today's mix gives 0.8370 against 0.8374 | code, 2026-12-26 (smoothing) |
| 37 | Dice loss | **No:** Dice was added and the loss weight removed at the same time, 2 seeds, one share (50%) | Low: the loss weight alone is in tonight's sweep | code, 2026-12-26 |
| 38 | Change against the last 15 s, in networks | Yes, 2 seeds, then 5 in 39 | Kept | report |
| 39 | Same with 5 seeds, and 5 s + 15 s | Yes; other windows (3, 10, 30 s) never swept | Low: correlated with the mix | report |
| 40 | Stable thresholds | Yes | Kept: expected-F1 threshold | report |
| 41 | Five more networks, 4 Hz inputs | Mostly: 5 seeds, but one setting each (learning rate, size). Conformer never tuned | Low: our own networks already agree closely (correlation 0.85) | code, 2026-12-26 |
| 42 | 4 Hz + 1 Hz networks, raw waveform | Mostly; the raw model has one setting, is weak (LONO AP 0.78) but the most different (correlation 0.58) | Low: pretrained models read the waveform better | code, 2026-12-26 |
| 43 | Channel dropout, loss weight undone | Partly: averaging rule chosen among 96 settings on these nights | Kept; its LONO score is slightly optimistic | code, 2026-12-26 |
| 44 | Second pass on starts and ends | Yes: 5 seeds, and the scorer could see a gain. Same inputs as the mix, no pretrained model | Yes in another form: 22 and 50 | code, 2026-12-26 |
| 45 | OSF-Base, pretrained on other people's sleep | Yes for the mix. **Settings barely swept:** learning rate 5e-5 and 2e-4 only, 10 or 20 epochs, seed 0, no lower rate | **Yes:** Approach 50, tonight | code, 2026-12-26 |
| 46 | Learning from unlabelled nights | **Not yet:** students also train for about twice as many steps (628 s against 300 s per fit), so a gain could come from training longer | Add a control with the same number of steps, tonight | code, 2026-12-26 |
| 47 | Hypnos, frozen | Partly: 5 seeds, but this model only looks at the past, and it was not fine-tuned | After SleepLM | code, 2026-12-26 |
| 48 | OSF with F3, O1, O2 | Running | Score it first | code, 2026-12-26 |
