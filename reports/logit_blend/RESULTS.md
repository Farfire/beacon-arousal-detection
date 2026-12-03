# Results: Fit-Night-Standardized Logit Blending with Moderate-Schedule Temporal Models

**Date:** 2026-12-03  
**Branch:** `experiment/2026-12-03-logit-blend`  
**Preregistration commit:** `3b302e66a9e61410ed93f382992f7cf1d751fdcd`  
**Implementation commit:** `bdda4042a1a57018cece114676ea87c34de4f339`  
**Protocol:** Unchanged V1 (`configs/cv.json`, SHA-256 `9d5825f10315fc6dee6042eec354459c468b4706ac883f555a2a476ab05e0c15`), CPU only, strictly 2 CPU threads, 0 fit warnings.  
**Decision:** **No promotion, ZERO Kaggle submissions.** Fit-night-standardized logit blending regressed every tested pair relative to both the matched local champion (`0.747288`) and raw-probability blending. Prespecified primary `zlogit_blend_champ_bitcn` scored pooled F1 `0.696517` (`-0.050771` vs local champion, `-0.033896` vs matched `prob_blend_champ_bitcn`). Live Kaggle verification was also blocked behind the locked macOS session.

## 1. Aggregate Metrics (All 281,520 Validated Seconds)

All scores are exploratory development scores on the reused 10 V1 nights, not untouched test estimates. Average precision (AP) measures threshold-free ranking quality (area under the precision–recall curve).

| Candidate | Pooled F1 | Precision | Recall | AP | Fold F1 `[0, 1, 2]` | Cal Cutoffs `[0, 1, 2]` | Runtime (s) |
|---|---:|---:|---:|---:|---|---|---:|
| `control_hgb_multiscale_smooth5` | **0.743295** | 0.826363 | 0.675402 | 0.841044 | `[0.7231, 0.7554, 0.7651]` | `[0.5848, 0.5749, 0.5621]` | 60.69 |
| `control_catboost_depth6` | **0.741658** | 0.715682 | 0.769591 | 0.842440 | `[0.7535, 0.6759, 0.7671]` | `[0.5246, 0.3436, 0.5756]` | 116.17 |
| `control_ensemble_hgb_catboost` | **0.747288** | **0.822733** | 0.684517 | 0.846310 | `[0.7246, 0.7587, 0.7730]` | `[0.6138, 0.5774, 0.5634]` | 2.03 |
| `zlogit_hgb_catboost` | 0.746820 | 0.822696 | 0.683757 | 0.837675 | `[0.7237, 0.7596, 0.7725]` | `[2.9054, 2.3201, 2.5744]` | 1.99 |
| `bitcn_w64_e12_pw` | 0.657627 | 0.638052 | 0.678440 | 0.757411 | `[0.6116, 0.6617, 0.7013]` | `[0.9839, 0.2284, 0.8137]` | 275.73 |
| `bigru_h48_e12_pw` | 0.641999 | 0.613521 | 0.673250 | 0.731825 | `[0.6242, 0.6537, 0.6531]` | `[0.9787, 0.7056, 0.9228]` | 264.49 |
| `prob_blend_champ_bitcn` | 0.730413 | 0.738108 | 0.722876 | 0.841207 | `[0.7103, 0.6792, 0.7921]` | `[0.6802, 0.2738, 0.7185]` | 2.04 |
| `zlogit_blend_champ_bitcn` *(primary)* | 0.696517 | 0.684513 | 0.708951 | 0.834509 | `[0.6587, 0.6775, 0.7450]` | `[3.6147, 1.9194, 2.5262]` | 2.03 |
| `prob_blend_champ_bigru` | 0.728808 | 0.781205 | 0.682998 | **0.850551** | `[0.7081, 0.6853, 0.7830]` | `[0.7783, 0.4634, 0.7392]` | 2.03 |
| `zlogit_blend_champ_bigru` | 0.695663 | 0.680300 | 0.711736 | 0.840379 | `[0.6774, 0.6866, 0.7177]` | `[3.6540, 2.1399, 2.6851]` | 2.03 |

## 2. Per-Night F1 Breakdown (Primary vs Matched Controls)

| Night | Fold | Champion F1 | `prob_blend_champ_bitcn` | Delta vs Champ | `zlogit_blend_champ_bitcn` *(primary)* | Delta vs Champ |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0.743075 | 0.764724 | +0.021649 | 0.741980 | -0.001095 |
| 1 | 1 | 0.834375 | 0.693587 | -0.140788 | 0.677844 | **-0.156531** |
| 2 | 2 | 0.661731 | 0.690071 | +0.028340 | 0.707855 | +0.046124 |
| 3 | 0 | 0.657604 | 0.730296 | +0.072692 | 0.689115 | +0.031511 |
| 4 | 1 | 0.636971 | 0.608696 | -0.028275 | 0.603693 | -0.033278 |
| 5 | 2 | 0.837324 | 0.860060 | +0.022737 | 0.820487 | -0.016837 |
| 6 | 0 | 0.730337 | 0.579479 | -0.150858 | 0.453545 | **-0.276792** |
| 7 | 1 | 0.820202 | 0.753954 | -0.066248 | 0.773953 | -0.046249 |
| 8 | 2 | 0.829299 | 0.836697 | +0.007399 | 0.714012 | **-0.115287** |
| 9 | 0 | 0.746479 | 0.775777 | +0.029299 | 0.747069 | +0.000590 |

Only 3/10 nights improved on `zlogit_blend_champ_bitcn`, while 7/10 regressed, including severe losses on nights 6 (`-0.276792`), 1 (`-0.156531`), and 8 (`-0.115287`).

## 3. Root-Cause Diagnosis

1. **Negative-tail domination in logit space (product-rule fragility):** Under ~2.8% positive prevalence, logit distributions are dominated by the deep negative tail (`mu ≈ -6` to `-9`, `sigma ≈ 2.3` to `3.7`). Averaging standardized logits acts as a geometric pool of odds where a strongly negative logit from either model vetoes a positive detection from the other (matching Kittler et al., 1998 on product-rule sensitivity to estimation errors). Even on the two well-matched tree models alone (`zlogit_hgb_catboost`), AP dropped `-0.008635` (`0.846310` -> `0.837675`) and F1 dropped `-0.000468`.
2. **In-sample fit-night vs. unseen-night dispersion shift:** Neural models are sharper in-sample on fit nights than on unseen nights. On fold 1, `bitcn_w64_e12_pw` fit-night `sigma` was `3.7279` vs. calibration-night `std = 2.1972` and validation-night `std = 2.5601` (and `bigru_h48_e12_pw` fit-night `sigma = 2.7655` vs. calibration `1.5691` and validation `1.8595`). Dividing by in-sample fit-night `sigma` therefore compressed unseen-night neural logits unevenly across folds, shifting standardized thresholds from `1.9194` (fold 1) to `3.6147` (fold 0).
3. **Persistent BiGRU ranking complementarity:** `prob_blend_champ_bigru` again beat the local champion's AP (`0.850551` vs `0.846310`, `+0.004241`), confirming genuine complementary ranking signal even at 12 epochs, though 50/50 blending with a weaker standalone neural model (`0.6420` F1) still hurt thresholded F1 (`0.7288`).

## 4. Independent Audit

`experiments/logit_blend_audit.py` -> `reports/logit_blend/audit.json` **passed** with zero warnings:
- All 3 matched V1 controls reproduced historical pooled F1 with `0.0` float delta (`0.743295`, `0.741658`, `0.747288`).
- All 10 candidates verified on all `281,520` seconds (`7,899` positive seconds), exact raw labels, fold assignments, calibration-only 201-quantile thresholds, `>=` binary decisions, sample-index hashes, and pooled/fold/per-night metrics.
- All 6 blends (3 probability blends + 3 fit-night-standardized logit blends) verified against saved fit/cal/val score and logit banks (`max_abs_diff <= 1e-12`, `max_stat_diff <= 1e-12`).
- Synthetic checks passed: unmasked-label zero-loss-change (`0.0`), BiTCN halo chunk-vs-full-sequence equivalence (`0.0`), and logit-clipping symmetry (`2.88e-11`).
- Full predictions, score/logit banks, feature caches, and PyTorch checkpoints remain local and git-ignored.

## 5. Live Kaggle Status and Next Hypothesis

- **Live Kaggle:** Blocked (`CGSSessionScreenIsLocked=true`, no Kaggle CLI installed, unauthenticated leaderboard HTTP 404, submissions API HTTP 401). Current rank, history, quota, and reset remain unverified; best public F1 `0.74500` (last live-verified 2026-11-27) is historical. ZERO submissions made; `0.81` objective remains unmeasured.
- **Next hypothesis (untested):** Pause further 50/50 score-level blending of standalone 502-feature BiTCN/BiGRU with the V1 tree champion. Instead, preregister a **second-stage temporal sequence/post-processing model or frozen-proposal candidate verifier** trained strictly on out-of-night fit-fold tree predictions (avoiding in-sample fit-night overconfidence and directly targeting the 145/157 missed events touched by proposals), or recover the missing continuous score banks for the preregistered sampled-label duration prior (`experiment/2026-11-28-duration-prior`).
