# Preregistration: Regularized Temporal Models with Calibration-Only Scaling

**Date:** 2026-12-02. **Branch:** `experiment/2026-12-02-regularized-temporal`. **Protocol:** unchanged V1 `configs/cv.json` (SHA-256 `9d5825f10315fc6dee6042eec354459c468b4706ac883f555a2a476ab05e0c15`). Two CPU threads; CPU only. This plan is recorded before implementation and training.

## Motivation and sources

The 2026-12-01 V1 experiment found that BiTCN on 502 normalized multiscale features improved ranking (AP) over the frozen local champion, while 25 epochs with `pos_weight≈35` saturated probabilities and yielded unstable thresholds. The prespecified follow-up tests whether shorter, narrower, more regularized unweighted BCE training plus calibration-only temperature scaling improves thresholded validation performance.

| Primary source | Link and access date | License/type | Motivates |
|---|---|---|---|
| Guo et al. (2017), *On Calibration of Modern Neural Networks* | https://proceedings.mlr.press/v70/guo17a.html (2026-12-02) | PMLR research paper | Fit a single positive temperature on calibration logits, then select the shared V1 cutoff grid on those scaled calibration scores. |
| PyTorch `BCEWithLogitsLoss` API | https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.binary_cross_entropy_with_logits.html (2026-12-02) | PyTorch BSD-style project documentation | Use numerically stable unweighted binary cross-entropy on the exact sampled fit targets. |
| PyTorch `Conv1d`, `GRU`, `LayerNorm`, `AdamW` docs | https://docs.pytorch.org/docs/stable/nn.html (2026-12-02) | PyTorch BSD-style project documentation | Reuse the previously audited per-timestep LayerNorm sequence architectures and optimizer APIs. |

No external data or pretrained weights are used.

## Frozen protocol and leakage controls

Use unchanged whole-night V1 fit/calibration/validation folds, uniformly sampled 60,000 center targets per fold (`seed=42+fold`), the shared 201-quantile calibration grid and `>=` decision rule. Fit `StandardScaler` on sampled fit rows only. Per-night robust normalization and ±60 s multiscale context are label-free, offline, and confined within each recording; full-night scoring is non-causal. Train loss uses only sampled fit labels. Fit temperature and choose cutoff using calibration nights only; never use validation labels for selection, and do not refit after calibration. Validate all 281,520 seconds once; save complete per-night predictions locally and independently audit hashes, fold/night metrics and leakage invariants.

## Candidates and decision rule

Train two 502-feature BiTCN configurations on exactly the V1 sampled labels: (A) hidden width 32, dropout 0.35, 7 epochs, unweighted BCE; (B) same architecture/training with positive-label smoothing 0.01 and negative-label smoothing 0.01 as a diagnostic only if implementation and runtime permit. If only one candidate fits the time budget, A is primary. Preserve per-timestep LayerNorm, 512-second core chunks, 64-second halos, AdamW (`lr=1e-3`, `weight_decay=1e-2`), cosine schedule and seed `42+fold`. Compare raw calibrated scores and calibration-only temperature-scaled scores against the frozen V1 tree+neural ensemble on matched folds/nights. Any logit blend uses a fixed 0.5 weight; its component logit standardization statistics are estimated on fit nights only (if available) and frozen before calibration. No outer-validation tuning.

Promotion/submission requires a clear robust pooled-F1 gain over the local champion, positive fold gains, gains on at least 8/10 nights without severe regressions, reliable calibration cutoffs, and a passing independent audit. Otherwise keep unpromoted and submit zero. All scores are exploratory development scores because the V1 nights have been reused.
