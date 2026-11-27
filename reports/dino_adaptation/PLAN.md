# Beacon DINOv2 adaptation on real proposals

## To-do list

- [x] Recover the overnight search result and reproduce the strong temporal reference.
- [x] Train heads for frozen DINO, last-two-block fine-tuning, and rank-4 LoRA on recent-mean-subtracted spectra.
- [x] Compare recent mean, earlier median, and the band-only and image-only controls.
- [x] Fit and score earlier-median LoRA at six epochs.
- [x] Finish the raw log-power control.
- [x] Test a 3 by 3 time-frequency median filter after earlier-median subtraction.
- [x] Finish the matched 2 by 2 subtraction/smoothing and frozen/LoRA comparison.
- [x] Render and inspect the before/after plot, including the smoothed variant.
- [x] Evaluate the past-only trigger and incremental spectral buffer.
- [x] Train and score a head for each time column.
- [x] Verify the final set of full-night predictions.
- [x] Quantify how much F1 is lost to missed events, false alerts, and partial overlaps.
- [x] Test separate start and end thresholds on the spectral-band control.
- [x] Check whether doubling the leading LoRA training budget to 12 epochs helps.
- [x] Check whether adding the numeric-only or smoothed frozen-head score to the six-epoch LoRA stabilizes it.
- [x] Save results, night-level uncertainty and runtime.

2026-11-27. Use cached DINOv2-small (Apache 2.0, ed25f3a31f01632728cabb09d1542f84ab7b0056) from facebook/dinov2-small. Freeze the proposal generator, temporal frame alignment, fixed-duration windows, the V1 recording splits and existing contrast reference scores. Candidate selection uses the original signal-only fit proposal recipe, contained in the 60,000 standard fit seconds. Calibration and validation use the union of that generator and the previous detector peaks. No annotation chooses evaluation windows. Score the entire 281,520 seconds. Use only the V1 calibration nights and 201 score quantiles for thresholds. Remote inference is disabled.

Compare fixed 12 s views at each timestamp: absolute log power, recent background subtraction (mean of earlier frames in the crop), and a robust earlier background (median of each frequency over 25 seconds before the crop's focal time, excluding the final 4 seconds). Preserve early DINO tokens in float16 locally. Match all models on a trained linear head and 108 numerical spectral features per candidate. Test a frozen head on each view. On the recent-subtracted view, compare rank-4 Q/V LoRA in the last two transformer blocks and full fine-tuning of those same blocks; test rank-4 LoRA also on the robust view. Use AdamW for six fixed epochs with fit-only standardization, no checkpoint selection using held-out nights. Use the exact previous candidate spread policy for the historical contrast fusion. Also check whether a fixed weaker addition to the existing strong temporal detector helps after the existing hysteresis decoder. Cached weights and images/signals stay local.

The 12 s centered image requires six future seconds from its anchor and is offline. Historical candidate generation also uses future context. Measure image/FFT, encoder and head compute per proposal at batch size one, separate from sample acquisition. For real-time use, Tesla's published principles of immediate inference and reusable temporal features are relevant, while the prior Beacon signal-only queue remains the validated streaming alternative.

Sources checked 2026-11-27: [DINOv2 paper](https://arxiv.org/abs/2304.07193), [LoRA paper](https://arxiv.org/abs/2106.09685), [Tesla AI Day 2021](https://www.youtube.com/watch?v=j0z4FweCy4M&t=3820s), [Tesla Autonomy Day 2019](https://www.youtube.com/watch?v=Ucp0TTmvqOE&t=4640s).

## Streaming follow-up

Check a bounded causal cascade on the prior signal-only detector. The trigger examines a completed second and a fixed cooldown of four seconds, selecting the calibration-only cutoff with highest positive-second coverage at a maximum 6% trigger budget. It never inspects a future peak. DINO reads a crop that ends at the completed second and its score can influence up to three subsequent outputs, never earlier outputs. Fit examples still come from the frozen label-independent fit proposals. Use a fixed rank-4 adapter and a matched trained frozen head, compare to the stream score with no vision contribution, and tune each final cutoff on V1 calibration only. Independently check a sliding two-second FFT and feature buffer against the full trailing spectrogram crop.

## Time-localized adapter follow-up

Compare a frozen temporal patch head and rank-4 LoRA on the same recent-background cache. Instead of one score per image, produce scores for the 16 time columns of the DINO image. Map column centers to time after resizing/cropping and use only labels in each fold's original 60,000-second mask for the loss. Repeated pixels can share a second and do not add unique labeled seconds. Use the same six-epoch budget, calibration and threshold grid. Map scores back to seconds by interpolation and the original 4 s taper. This tests whether the earlier window-level classifier lost information about event boundaries.

## Input controls

The main head uses both 384 DINO features and 108 numerical band features. Train one head with just the band features and one with just the frozen image features. Preserve the random initialization of the corresponding head weights, candidate IDs, sample masks, fit budget, both reference detectors, blend strength and calibration rules. Compare the joint head directly with the band-only head through paired resampling of complete validation nights.

Related work for a future head designed for biosignals: [Ehrlich et al. on multichannel raw-signal U-Nets](https://pmc.ncbi.nlm.nih.gov/articles/PMC11247076/), [Gong et al. on masking spectrogram patches during pretraining](https://arxiv.org/abs/2110.09784), and [Lin et al. on reusing temporal features on edge devices](https://hanlab.mit.edu/projects/tsm). These papers use different tasks or datasets.

## Spectrogram denoising

Subtracting the ordinary frequency profile is baseline correction. To separately test whether removing isolated fluctuations improves detection, apply a fixed 3 by 3 median filter to the earlier-median residual. It smooths over adjacent time and frequency bins within each channel. Use the same recent numerical band features, frozen DINO and linear head, training masks and seeds, fusion strength, and calibration. Compare this to earlier-median subtraction without smoothing, including precision, false alerts, and missed short events. The fixed filter was added before seeing a score for that configuration.

Cross the smoothing setting with rank-4 LoRA using the same six-epoch budget and cached preprocessed inputs. This follow-up tests whether the filter helps the adapter as well as the frozen head.

## Boundary thresholds

Extend each interval above the entry cutoff left and right using separate margins. On the numerical-only addition, compare logit margins of (0.5, 0.5), (0, 0.5), (0.5, 0), (0.3, 0.8), and (0.8, 0.3). Select both the cutoff and margins only on the original calibration nights. Check symmetric output against the existing interval decoder and compare to the fixed symmetric numerical result.

## Longer adapter training

Replay the successful earlier-median LoRA architecture with the same initialization, sampling, estimator settings and fusion, doubling the fixed training budget from six to twelve epochs. Report the twelve-epoch result as a follow-up chosen after the six-epoch development result. Do not select checkpoints on any validation night.

Compare two fixed equal-weight averages of the proposal-level logit additions. Average the six-epoch earlier-median LoRA with either the numerical features head or the smoothed-spectrogram frozen head. Add 0.35 times the average to the unchanged reference logits. The two alternatives are follow-ups to available development results.
