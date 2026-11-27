# DINOv2 on real Beacon candidates

## Initial matched comparison

The previous overnight nested search completed all 96 grid cells. Its best fixed addition scored 0.77384 on the V1 outer folds, below the 0.78406 temporal reference that it was compared against. The original extra rotation jobs failed before fitting due to the supervisor resolving the virtual environment executable symlink. They supplied no rotation performance. The recovery report is at the previous research-recovery branch commit 3b48d4b.

This run supersedes the earlier frozen DINO study with identical detector-generated proposal identities and fold-specific learned heads. The initial recent-background variants used 2,250 to 2,468 fit proposals per group, of which 259 to 373 were positive. Annotation did not select the calibration or validation windows. Per-second output always includes the base detector at locations with no vision decision. Fit masks and calibration-night roles remain unchanged.

With the historical contrast detector, the trained frozen head reached **0.75535**, and rank-4 Q/V LoRA reached **0.76297**. LoRA increased recall from 76.92% to 82.38% and reduced misses of short events from 78 to 60 versus the matched frozen head, at a higher false-alert rate (3.53/h versus 2.94/h). LoRA uses 12,781 trainable parameters including the 493-parameter final head.

The stronger temporal plus U-Net hysteresis reference reproduced **0.79254**. The fixed 0.35 logit addition from the frozen head reached **0.79536**. Eight nights improved, two regressed, and the largest individual night regression was about 0.0154. The same addition from LoRA scored **0.79247** and missed 95 short events versus 102 for the reference. This development comparison uses the same ten recordings as prior model selection.

## Tesla and Beacon latency

Tesla described processing frames as soon as they arrive with batch-one inference on dedicated hardware and data held in fast on-chip memory. In 2021 it described passing already encoded multi-camera features into a temporal queue and video module. Beacon's original signal-only queue was validated on all 281,520 seconds, with a one-second acquisition interval and about 0.20 ms compute per decision. The vision addon on this Mac had a separate batch-one benchmark of 64 warmed observations. From available samples to answer, the median was 29.61 ms and P95 39.73 ms during the training campaign. About 4.00 ms was spectrogram and image preparation and 25.10 ms was model execution at the median. The centered version additionally needs six seconds of future signal. An equivalent trailing STFT buffer was verified against recomputed windows before the causal full-night comparison. [Tesla on temporal features](https://www.youtube.com/watch?v=j0z4FweCy4M&t=3820s) · [Tesla on onboard processing](https://www.youtube.com/watch?v=Ucp0TTmvqOE&t=4640s)
