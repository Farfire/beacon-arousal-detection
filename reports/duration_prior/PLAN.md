# Preregistered sampled-label duration veto — 2026-11-28

## Hypothesis and scope

The current proposals touch most missed events, but a verifier requires fresh out-of-night fit predictions. Before that larger experiment, test the optional soft duration prior as a bounded acceptance-only ablation. It can suppress implausible false alerts; it cannot create new proposals or repair boundaries at a fixed cutoff. Earlier hard duration/gap filters were negative. This differs by learning a smooth duration scale from fit labels and preserving proposals within each cutoff.

Primary: upper-tail-only duration penalty on the frozen six-epoch robust LoRA/temporal blend. Secondary: two-sided penalty on that bank. Also run both on the matched band-only and temporal-only banks. No selection between banks or penalty families from validation. No further shapes, strengths, features or cutoffs after looking at results. No final competition fit or upload this run: live Kaggle blocked by locked Mac; independent calibration transfer still unverified.

## Unchanged protocol

Use configs/cv.json byte-for-byte: seed42+fold, original whole-night fit/calibration/validation, uniform60000 sampled fit seconds. Base models, features, weights, full-night normalization and future context remain frozen and offline. Reuse existing saved scores and DINO additions, no refit and no new model download. Replay all three matched no-prior controls against saved binary predictions. Historical public/local champions' frozen prediction metrics are independently recomputed as audit references, not claimed as refits.

Duration fitting reads only labels at the same selected fit seconds. Given T total fit seconds and K=60000, first-order inclusion p1=K/T and adjacent-pair inclusion p2=K(K-1)/(T(T-1)). Estimate positive seconds as sampled positives/p1. Estimate event starts as selected adjacent 0->1 transitions/p2 plus selected first-second positives/p1, separately within nights. Their ratio estimates mean within-recording event duration; the totals are unbiased but the ratio is not. Log observed starts and sampled positives. Clip mean to [3,30] seconds; if zero observed starts or zero positives, disable the prior for that fold (no arbitrary fitted fallback). This preserves unique label budget; no full-fit event histogram. Boundary censoring and noisy ratio remain limitations.

Fixed lognormal shape sigma=.6; mu=log(mean)-sigma^2/2. Two-sided penalty is max(0, logpdf(mode)-logpdf(duration)); mode=exp(mu-sigma^2). Upper-tail penalty is zero at/below mean, max(0,logpdf(mean)-logpdf(duration)) above mean. It is continuous at the mean. These shapes are hypotheses, not fitted distributions or physiologically validated priors.

## Calibration and decisions

Use same201 unique quantiles of calibration probability, clipped to [1e-6,1-1e-6] for logits. At cutoff c in logit units, frozen candidate intervals are maximal runs of score>=c-.5, retaining only intervals whose peak>=c. For strength lambda in [0,.1,.25,.5,1], retain interval iff peak-c>=lambda*penalty(duration). All comparisons >=. No boundary changes. Proposals fixed across strengths for a given cutoff, not across cutoffs. Strength0 exactly reproduces existing .5-logit hysteresis. Select cutoff and strength by calibration-second F1 only. Ties prefer smaller strength, then earlier ascending cutoff. Primary settings frozen before any outer evaluation.

Save every calibration trial, selected rule, sampled-mask hash, duration estimate, scorebank hashes, per-night predictions, pooled/fold/night F1/precision/recall/event metrics, versions, runtime and warnings. Recompute pooled F1 from every validation second, never a fold mean. Save per-third calibration diagnostics without changing selection. Assert replay equality and independently audit saved predictions.

## Sources and compatibility (accessed 2026-11-28)

- https://arxiv.org/abs/2202.07925 and https://arxiv.org/pdf/2202.07925 — ActionFormer, Zhang/Wu/Li. Predicts per-time scores and boundary distances; classification focal loss and DIoU regression. Motivates future boundary head, NOT the duration-veto algorithm. No explicit learned duration prior in this paper. Video task and fine-grained video features differ from Beacon; no weights/features reused.
- https://github.com/happyharrycn/actionformer_release and https://github.com/happyharrycn/actionformer_release/blob/main/LICENSE — author code MIT, verified. No code copied, models/data downloaded or claim of reproducing ActionFormer.
- https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.lognorm.html — official probability density and scale convention, SciPy BSD-3-Clause. Used to check lognormal penalty formula; installed NumPy/SciPy only.
- reports/FINDINGS.md — prior duration and missed-event audits motivate this ablation; full-data duration histogram NOT used to fit fold priors.

## Completion gates

No promotion on a small gain, concentration in one fold, unstable calibration or more missed short events. Existing development nights are repeatedly reused and exploratory. No live score claim without successful access; .81 remains a target. Update main registry/progress/TODO/findings without merging experiment code. Push only explicit scripts/configs/aggregate reports; scores/predictions local and ignored.
