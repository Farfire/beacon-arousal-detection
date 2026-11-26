# Beacon temporal queue and DINOv2 candidate rescoring

## What the 0.900 result measured

The earlier DINOv2 score came from 320 balanced windows with event anchors supplied. This experiment scored 281,520 seconds across ten complete validation nights. The 5,982 autonomous candidates contained 1,499 positive anchor seconds. The frozen detector achieved F1 0.75584. A second-stage logistic classifier on spectral statistics achieved 0.75429 after fusion. Adding DINOv2 embeddings on the same anchor windows achieved 0.75249. It reduced completely missed events from 121 to 112, with the short-event miss count still at 74, and lowered precision from 74.45% to 73.68%. Across the three groups, DINO candidate average precision was 0.549, 0.441 and 0.551. One group favoured the spectral classifier.

The fixed proposal neighborhoods covered 7,024 of 7,899 annotated positive seconds (88.92%) and intersected 856/868 events. Their hypothetical F1 ceiling with perfect labeling inside the neighborhoods and zero positive predictions outside is 0.941. The actual fusions preserved the base score outside those neighborhoods. An event intersection can be a single second. The 16% of night seconds covered by proposal neighborhoods include many negative seconds. DINOv2 features were computed in batches of 16 on the local Apple GPU, using cached Apache-2.0 weights. Window rendering and model inference remained local.

## Tesla-inspired implementation and controls

At AI Day 2021, Tesla described encoding camera frames, storing intermediate features in a time- or distance-indexed queue and passing them to a video module with downstream task heads. Beacon uses a single 12-channel 250 Hz sample stream, projects each completed second once, retains up to 62 seconds of hidden features, and uses a lightweight temporal convolution to estimate the arousal state. An additional variant has distinct start and end heads. The stream allocates fixed-size state, computes the new one-second spectrum, updates the trailing reference from its ring buffer, and processes new frames as they arrive. The offline network learns from the historical 646 contrast inputs, whose normalized/contextual features use the whole night. [Tesla AI Day](https://www.youtube.com/watch?v=j0z4FweCy4M&t=3820s) · [Temporal convolution reference](https://arxiv.org/abs/1803.01271)

All continuous models use the original V1 night splits, the same 60,000 sampled fit labels per fold, cutoff selection on the designated calibration night, and the shared 201-point quantile grid. Auxiliary boundary losses are masked to sampled adjacent labels. The neural optimizer sees fit nights only. The shorter high-dropout runs were defined after the first comparison and lowered standalone F1. Selection and repeatability checks reuse validation nights, and anonymous recording keys cannot establish person-level independence.

## First fits and fixed blend weights

- Pointwise spectral residuals and sleep stages, F1 0.44958.
- Causal queue using the same features and sleep stages, 0.63225. Adding start and end heads gives 0.63873. Signal-only streaming gives 0.50555 and 21.75 false alerts per hour.
- Rich offline queue, 0.73012. Its 50% blend gives 0.76322.
- Rich offline queue at 10% weight, 0.76426, improvement in all three groups and nine of ten nights. Short-event misses fall from 74 to 67 and unmatched alarms increase from 3.20/h to 3.44/h.
- Rich offline queue at 25% weight, 0.76712. Four nights improve, and the first group regresses. Misses of events up to five seconds increase from 74 to 98. The precision rises to 85.92% and recall falls to 69.29%. Selecting among weights using calibration alone gave 0.76569, with 86 short-event misses.

The comparison uses one-to-one event matching at a minimum overlap of 10% of union duration. A completely missed event has zero predicted positive seconds inside its labeled interval. False alerts are unmatched predicted intervals per hour of recording. The official competition score is pooled binary F1 per second. All results here are local development estimates.

## Reproduction

From this worktree, use the original Beacon dataset for `--data`, the spectral cache from the preceding morphology worktree for `--psd`, the spectral-contrast cache for `--contrast`, and the ignored local directory `artifacts/temporal_queue` for `--output`. Run `temporal_queue.py` for each variant in the plan, optionally with the listed dropout and optimization seed offsets. Then run `queue_fusion.py offline_rich causal_stage causal_boundaries`, `queue_repeatability.py`, `queue_short_events.py`, and `queue_stream.py --full`. Run `queue_candidates.py` in the local Transformers environment with DINOv2 already cached. Each individual experiment is limited to two host CPU threads. Exact sources, parameters and per-fold/per-night metrics are in the aggregate JSON. Full predictions, cache entries and trained weights are local.

## Repeated fits and protection for short events

The 10% fusion reached 0.76426, 0.76528 and 0.74751 across three training initializations with identical fit samples. Averaging the three neural outputs and assigning them 25% of the final score raised F1 to **0.77632**, an increase of **0.02048** over the frozen contrast blend. Six of ten nights and two of three groups improved. False alarms fell from 3.20/h to 2.07/h. However, precision 86.14% came with recall 70.65%, and 97 of 190 short events were entirely missed. The 10% three-seed blend reached 0.76398, improved nine nights and missed 70 short events.

The **short-event cutoff policy** scored **0.77280**. Pooled precision was 77.66%, recall 76.91%, and false alerts 3.94/h. Short events entirely missed fell from 74 to 60, and all completely missed events fell from 121 to 102. All three validation groups improved despite four of ten individual recording scores declining. The policy picks its two thresholds from calibration data only. Its short-proposal mask derives from the frozen predictions. It uses the annotations only to choose calibration cutoffs. The recording-resampled 95% ranges of F1 changes were +0.00065 to +0.05429 for 25% fusion and −0.00020 to +0.03898 for the short-event policy. These summarize variability on the same ten development nights. There is no independent confirmation of improvement.

## Raw streaming verification

Replayed all 281,520 validation seconds in randomly sized chunks of 1–629 samples, resetting on recording boundaries. Maximum absolute deviation from offline execution of the identical causal model was 0.00000152 probability units. The median of ten per-night median compute times was 0.198 ms per completed second. The worst night-level 95th percentile was 0.354 ms. This includes spectral extraction, rolling residuals, neural forward pass and sigmoid. Sample arrival still takes one full second per input. On matched signals, the model's median predicted start lag was two indices, or about three seconds after the annotated onset including acquisition. This live-capable model scored 0.50555 without expert stages. The strongest blends use whole-night features and are offline.

## Decision

Carry forward the three-seed offline blend and the short-event cutoff policy to an independent comparison. The former is the higher-F1, lower-false-alarm option. The latter is the better development operating point for short-event recall. Existing champion designation was retained, with zero new Kaggle submissions. DINOv2 rescoring has lower priority after the negative end-to-end test.

Verified 35 scored configurations and references across 281,520 seconds each. Recomputed their pooled, per-group, and per-night metrics directly from the prediction CSVs. Verified calibration-cutoff agreement and exact recording/second/target alignment. The campaign ran 27 neural fold fits and six second-stage logistic fits. Models and raw data remain out of Git.
