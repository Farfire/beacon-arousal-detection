# Approach 31 results: full-night neural ensemble (2026-12-11/12)

All scores are **exploratory development scores** on the 10 labelled nights, reused across many earlier approaches. They are not hidden-test estimates and are not comparable with Kaggle F1 or the friend's reported 0.86 (unknown metric and test set). [Plan and addendum](PLAN.md) · [Full metrics](summary.json) · [Event analysis LONO](events_lono.json) / [V1](events_v1.json) · Code: `experiments/fullnight_*.py` on this branch.

## Primary result (preregistered in the plan addendum before stage B scores)

`champion_plus_neural_equal_rankgauss`: 0.5 × tree champion + 0.5 × equal average of BiGRU, temporal CNN and 1D U-Net; each neural model's configuration and epoch chosen per fold on calibration F1 among rank-Gauss configurations; threshold on calibration nights (201-quantile grid, `>=`).

| Protocol | Model | F1 | Precision | Recall | AP | Nights improved | Fold thresholds |
|---|---|---|---|---|---|---|---|
| V1 | Matched tree champion | 0.7473 | 0.8227 | 0.6845 | 0.8463 | – | 0.614 / 0.577 / 0.563 |
| V1 | Neural ensemble alone | 0.7505 | 0.8109 | 0.6986 | 0.8422 | – | 0.729 / 0.510 / 0.485 |
| V1 | **Primary** | **0.7684** | 0.8547 | 0.6979 | **0.8821** | 6/10 | 0.664 / 0.504 / 0.515 |
| LONO | Matched tree champion | 0.7509 | 0.7493 | 0.7525 | 0.8284 | – | 0.42–0.62 |
| LONO | Neural ensemble alone | 0.7887 | 0.7796 | 0.7979 | 0.8748 | – | 0.31–0.81 |
| LONO | **Primary** | **0.7852** | 0.7658 | 0.8055 | **0.8867** | 7/10 | 0.29–0.71 |

V1 matched control reproduces the historical champion exactly (0.747288, AP 0.846310). Per-night F1 change, primary minus champion, nights 0–9: V1 `+.014 −.022 +.077 +.091 −.025 +.022 −.012 +.010 +.020 −.029`; LONO `+.043 −.041 +.086 −.038 +.077 +.029 +.044 +.036 +.016 −.024`. Pooled F1 is computed over all validated seconds (V1 281,520; LONO the same seconds, each night once).

Secondary (not preregistered as primary): the original any-normalization pool `champion_plus_neural_equal` scored V1 0.7599 / LONO **0.7967**; weighted variants were not better than equal weights (V1 0.7653, LONO 0.7838 for the rank-Gauss pool).

## Stage A: normalization (fixed config L=1024, pos_weight √(neg/pos), dropout 0.2, 2 seeds)

| Normalization | Held-out signals used | LONO F1 TCN / GRU / U-Net | V1 F1 TCN / GRU / U-Net | Mean calibration F1 (rule) |
|---|---|---|---|---|
| fitscaler | none | 0.732 / 0.691 / 0.700 | 0.633 / 0.681 / 0.647 | 0.7585 |
| robust (median/IQR) | whole night, label-free | 0.762 / 0.712 / 0.748 | 0.732 / 0.586 / 0.679 | 0.7582 |
| zscore | whole night, label-free | 0.768 / 0.753 / 0.752 | 0.727 / 0.691 / 0.701 | 0.7720 |
| rankgauss | whole night, label-free | 0.769 / 0.758 / 0.751 | 0.724 / 0.686 / 0.704 | **0.7740** (chosen) |

Per-night label-free normalization clearly beats a scaler fitted on training nights. Choosing normalization per fold by calibration F1 was worse than any fixed per-night choice (e.g. LONO U-Net 0.727): selection over many candidates overfits 1–2 calibration nights.

## Stage B: context, imbalance, regularization (rank-Gauss, 16 configs × 3 models × 2 seeds × 13 folds)

Best configs by mean LONO calibration F1 (no held-out labels): BiGRU L=256 √-weight dropout 0.1 (0.773), TCN L=256 √-weight dropout 0.1 (0.792), U-Net L=2048 √-weight dropout 0.1 (0.777). √(neg/pos) class weighting and dropout 0.1 were preferred over unweighted BCE and dropout 0.3; context length mattered less than in approach 28. Calibration-selected single models stayed below the ensembles (LONO TCN 0.767, U-Net 0.767, GRU 0.766; V1 0.728 / 0.715 / 0.682).

**Saturation and overfitting (LONO, rank-Gauss, mean over runs):** share of calibration probabilities > 0.99 at epoch 32 was 0.4% (GRU), 1.2% (TCN), 0.0% (U-Net), against near-0/1 saturation in approach 28. Fit vs calibration BCE at epoch 32: GRU 0.025 vs 0.041, TCN 0.018 vs 0.045, U-Net 0.029 vs 0.052; calibration AP still rose from epoch 16 to 32, so the 32-epoch schedule is not obviously too long.

## Event-level errors (annotated event detected if any second is predicted positive)

| Protocol | Model | Events detected | Missed ≤5 s events | False alarms (segments / seconds) |
|---|---|---|---|---|
| LONO | Tree champion | 736/868 | 76/190 | 247 / 1,268 |
| LONO | Primary | 750/868 | 79/190 | 214 / 1,058 |
| V1 | Tree champion | 703/868 | 96/190 | 170 / 737 |
| V1 | Primary | 706/868 | 101/190 | 125 / 534 |

The gain comes mostly from fewer false alarms and better coverage of detected events (LONO mean coverage 0.708 → 0.759), not from recovering short events: ≤5 s events remain the main miss.

## Final fit and submission candidate (not uploaded)

Fit nights 0–7, calibration nights 8–9, no refit; neural configs from [final_configs.json](final_configs.json), 5 seeds each, epoch 32 chosen on calibration for all three. Threshold 0.586; calibration F1 0.844 (calibration nights, not held-out). 145,260 rows, 3,784 predicted positive seconds (2.6%). SHA-256 `625359aa7be4a3eeb538efe49e736d10860749c4fe827e34da0ea36c32aa6e31`. [Manifest](final_manifest.json). The CSV stays local and git-ignored. No Kaggle upload: no Kaggle credentials or working browser access in this session, so live quota and reset could not be checked (RULES.md).

## Protocol notes, runtimes and versions

- Neural V1 runs use contiguous sequences with loss only on the exact V1 60,000 sampled fit seconds; LONO neural runs use every fit second while trees keep 60,000. Part of the LONO neural gain may come from that difference.
- Inference covers every second of each held-out night (windows of length L, stride L/2, central half kept).
- Compute: HubIA had all 11 GPU slices occupied with multi-hour queues, so with the user's permission everything ran on the MacBook (M1 Pro): TCN/U-Net on MPS (~30 s/run), BiGRU on CPU with 2 threads (~5 min/run; MPS GRU took > 20 min/run). Trees ~70 s/fold, 2 threads. 936 neural runs total (312 stage A, 624 stage B). Data were staged to HubIA HOME (checksummed) but no HubIA job ran.
- Versions: Python 3.10.11, torch 2.14.1, numpy 2.2.6, scikit-learn 1.7.2, catboost 1.2.10, scipy 1.13.1. Seeds: trees 42+fold; neural 1000×(42+fold)+{0,1}; final 42000+{0..4}.

## Failures and unfinished

- Not done: blending the strongest neural model with the approach 22/23 temporal/U-Net pipeline (its score banks are missing, see FINDINGS 30 Nov).
- First launch of the TCN/U-Net process passed all folds as one argument (zsh word-splitting) and ran only `v1` fold 9 → IndexError; relaunched, no results affected.
- The orchestrating agent session ended around 00:30 CET; the grid itself finished at 01:31, but analysis, final fit and records waited until 09:30.
- 0.86 was not reached or measured on any protocol.

## Follow-up checks, 12 December 2026 (after the Kaggle upload)

Kaggle public F1 of the uploaded final-fit candidate: **0.72714** (public champion HGB 0.745; tree ensemble from approach 10 0.65459). Follow-up runs reuse both protocols; configurations are the fixed ones in [final_configs.json](final_configs.json) (chosen from LONO calibration F1), epoch chosen per fold on calibration nights. [followup_summary.json](followup_summary.json) · script `experiments/fullnight_followup.py`.

| Variant (tree + neural, 0.5/0.5 unless noted) | V1 F1 | V1 nights > champion | LONO F1 | LONO nights > champion |
|---|---|---|---|---|
| Matched tree champion (60,000 fit seconds) | 0.7473 | – | 0.7509 | – |
| Tree champion on **all** fit seconds, alone | 0.7403 | 5/10 | 0.7509 | 5/10 |
| Exact uploaded recipe: fixed configs, 5 seeds, 32 epochs | 0.7512 | 5/10 | 0.7830 | 7/10 |
| Same, 2 seeds | 0.7506 | 6/10 | 0.7854 | 7/10 |
| 64-epoch schedule, 2 seeds | 0.7535 | 6/10 | 0.7936 | 7/10 |
| 5 seeds + all-fit-seconds trees | 0.7754 | 8/10 | 0.7852 | 8/10 |
| Neural only, equal average, 5 seeds | 0.7278 | 5/10 | 0.7870 | 7/10 |

- **Data budget is not the explanation for the LONO gain:** fitting the trees on every fit second leaves LONO F1 unchanged (0.7509) and lowers V1 (0.7403), consistent with approach 11.
- **The exact uploaded recipe is weaker locally than the calibration-selected primary under V1** (0.7512 vs 0.7684) but similar under LONO (0.7830 vs 0.7852). Its Kaggle 0.727 sits between.
- **More seeds and a longer schedule give no consistent gain.** Changes of ±0.02 V1 F1 between 2 and 5 seeds of the same configuration (neural-only 0.7516 → 0.7278) show that V1's single calibration night makes thresholded F1 noisy. Differences below ~0.02 are not reliable on these 10 nights.
- Compute: MacBook (HubIA fully booked); 195 new neural runs plus 13 tree folds, 10:31–12:16 CET.

## Kaggle candidate set, 12 December 2026 (prepared, upload by Fabian)

Each CSV answers one generalization question. All use the same final fit (nights 0–7 fit, 8–9 calibration, no refit) and the same threshold rule. Local scores are exploratory (`experiments/fullnight_candidates.py`, fixed configs, calibration-only epochs and thresholds); manifests: `manifest_<name>.json`.

| CSV | Question | V1 F1 | LONO F1 | SHA-256 (prefix) |
|---|---|---|---|---|
| A uploaded: HGB+CatBoost + neural | (reference, Kaggle 0.72714) | 0.7512 | 0.7830 | `625359aa7be4` |
| **B** HGB + neural | Does dropping CatBoost generalize better? (HGB alone 0.745 vs HGB+CatBoost 0.655 on Kaggle) | 0.7656 | 0.7872 | `19879e1f7d5b` |
| **C** neural only | Do the trees help on the test nights at all? | 0.7278 | 0.7870 | `e47d2d63306f` |
| **D** HGB + 64-epoch neural (2 seeds) | Does longer neural training help on test? | 0.7710 | 0.7926 | `fd8319b4d34a` |
| **F** HGB+CatBoost on all fit seconds + neural | Does more tree training data help on test? | 0.7754 | 0.7852 | `f7b9e1b311d6` |
| E HGB alone (public champion recipe) | (reference, Kaggle 0.745) | 0.7433 | 0.7512 | – |

Rule for reading the results: pick the final Kaggle selection by local LONO evidence plus public score together; public differences below ~0.02 are within noise and must not drive threshold or weight tuning.

## Public Kaggle results for candidates B, C, D and F

Fabian's screenshot shows four completed manual submissions. The public scores and local replay below refer to separate evaluations.

| Candidate | Public F1 | V1 F1 | LONO F1 | Predicted positive seconds across all test nights |
|---|---:|---:|---:|---:|
| C, neural only | **0.75953** | 0.72776 | 0.78703 | 3,999 |
| Standalone multiscale HGB | 0.74500 | 0.74330 | 0.75124 | |
| F, neural + all-fit HGB/CatBoost | 0.73846 | 0.77538 | 0.78525 | 3,756 |
| D, two-seed longer-schedule neural + HGB | 0.73153 | 0.77097 | 0.79261 | 3,793 |
| A, neural + HGB/CatBoost | 0.72714 | 0.75120 | 0.78305 | 3,784 |
| B, neural + HGB | 0.71986 | 0.76557 | 0.78723 | 3,770 |

C averages five seeds per architecture and gives equal weight to the BiGRU, dilated temporal convolutional network and 1D U-Net. All three used the epoch-32 checkpoint for the submitted file. Fit nights were 0–7, with checkpoint and cutoff selection on nights 8–9. A, B and F reused C's neural score bank, with a separate calibration cutoff per recipe. D also changed seed count, so B vs D cannot isolate training duration. The positive counts are over all five test nights and cannot establish precision or recall on the public subset. Rank, private scores, submission timestamps and quota were not verified in the screenshot.

The exact C replay confirmed the saved pooled F1 under both protocols. Under LONO it missed 85 of 190 annotated events of at most five seconds and produced 190 predicted runs with no overlap with an annotated event. Under V1 it missed 83 of 190 and produced 253 such runs. This motivates the [paired TCN loss ablation](https://github.com/Farfire/beacon-arousal-detection/blob/72ba8aa/reports/fullnight_neural/PLAN.md#short-arousal-loss-weighting-12-december-2026). C and standalone HGB are the public references. Public F1 was not used for any cutoff or weight fitting.

## Short-event weighting and matched neural-only replays

**Short-event loss ablation.** HubIA Slurm 13606 completed all 52 A100 fits in 22:17. Two matched TCN seeds (0 and 1) were replaced in C, with all other architecture probabilities frozen. Doubling the loss weight on fit-night events of at most 5 s gave V1 F1 **0.72474** (CUDA control **0.72745**) and LONO **0.78503** (CUDA control **0.77989**, four of ten nights improved). In LONO, it recovered eight short events relative to that control (misses **90 → 82**), with five additional false-alarm runs (**174 → 179**). C scored **0.78703** and missed 85 short events. The preregistered checks did not pass. [Fold and night metrics](short_event_summary.json) · [Code and plan](https://github.com/Farfire/beacon-arousal-detection/blob/72ba8aa/reports/fullnight_neural/PLAN.md#short-arousal-loss-weighting-12-december-2026).

**Neural-only replay.** For the same two seeds and three architectures, the 64-epoch schedule gave V1 **0.75390** versus **0.75165** for 32 epochs, and LONO **0.77397** versus **0.78265**. Checkpoints were chosen on calibration nights, so this compares schedule lengths with early checkpoint selection. The five-seed schedule mixture (two 64-epoch-schedule seeds plus three 32-epoch-schedule seeds per architecture) gave V1 **0.73471** and LONO **0.77840** versus C's **0.72776** and **0.78703**. More seeds helped LONO when holding the 32-epoch schedule fixed and hurt V1. [Replay metrics](neural_schedule_replay.json) · [Replay script](https://github.com/Farfire/beacon-arousal-detection/blob/4256252/experiments/fullnight_neural_replay.py).

**Individual errors.** Under LONO, C missed **85/190** short events versus **45/678** longer events. Of the 85 short misses, 11 peaked within 0.05 of their night-specific cutoff and 44 peaked below half the cutoff. Two illustrative event peaks were 0.512 against 0.520 and 0.087 against 0.730. C also overpredicted 741 negative seconds within runs that overlapped an annotated event, alongside 190 entirely unmatched predicted runs. This supports investigating score discrimination and event boundaries before changing a global cutoff. It does not identify sensor noise as the cause. Per-second scores and the example plot are local artifacts.

**Next trial.** [Frozen paired input and training schedule plan](https://github.com/Farfire/beacon-arousal-detection/blob/4256252/reports/fullnight_neural/PLAN.md#tcn-input-and-schedule-comparisons-12-december-2026). HubIA Slurm 13617 accepted the 104-fit run. The separate Colab notebook could not allocate a T4 because the account was at its concurrent-session limit. No results or submissions from the new trial yet.

## Individual architectures and short-event routing

**Standalone replay.** For each model family, average the same five seeds used in C and select the checkpoint and cutoff on calibration nights. Match whole-night V1 and LONO splits. No model was retrained for this replay. The pooled F1 in V1 / LONO was BiGRU **0.68032 / 0.74568**, temporal CNN **0.72889 / 0.77329**, and 1D U-Net **0.71592 / 0.76392**. C scored **0.72776 / 0.78703**. The CNN caught ten additional short events in LONO (75 misses versus 85 for C) while producing 317 unmatched predicted runs versus 190 for C. No architecture-only candidate was promoted.

**Duration-gated rescue.** Keep every baseline positive second and exclude any proposal touching an existing detection. Compare 3–5-second proposals from an ensemble cutoff at half the selected threshold, proposals from the union of single-family scores above half their respective cutoffs, and a fixed three-second window around a sufficiently strong CNN peak. Score each proposal by the average across its seconds of the median of the three per-family probabilities relative to their calibration cutoffs. The acceptance cutoff is chosen on calibration nights only and can reject all extra windows. The overlap ceiling among C's 85 short LONO misses was **24**, **24**, and **35** respectively, before false alarms or missed seconds were considered.

- Ensemble proposals: LONO **0.78539**, 82 short misses, 204 false-alarm runs. V1 reproduced C.
- Independent-family proposals: LONO **0.78337**, 80 short misses, 215 false-alarm runs. V1 reproduced C.
- CNN peak proposals: LONO **0.78632**, 83 short misses, 204 false-alarm runs. V1 **0.72590**.

None improved pooled F1. The audit verified that all original C positive seconds were retained. All figures are exploratory. [Full metrics](duration_gate_summary.json) · [Replay code](https://github.com/Farfire/beacon-arousal-detection/blob/9a39e95/experiments/fullnight_duration_gate.py).

**Learned short-event verifier.** HubIA job 13619 completed all 13 folds. The depth-five CART verifier used 174 local/context features and scored the same fixed three-second CNN peak proposals as the earlier gate. LONO F1 was **0.78392**, below C's **0.78703**; it left C's 85/190 short misses unchanged and increased unmatched false-alarm runs from **190 to 214**. V1 reproduced C exactly. The specialist was not promoted; its fold outputs remain in the local git-ignored cache. [Code and plan](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-12-12-short-arousal-weighting).

## TCN input and schedule comparison, 13 December 2026

HubIA job 13617 completed **104 paired fits** (two seeds, four treatments, 13 V1/LONO folds; prod10 A100, 24:55). Every candidate adds two fresh TCN seeds to C's existing five TCN seeds, with GRU and U-Net frozen. The treatment conditions were unchanged 126 inputs, 90 retained inputs, isolated amplitude-spike suppression, and a 64-epoch schedule. Results are exploratory development scores; per-night variation and the previously measured seed noise matter more than small pooled differences.

| Added TCN condition | V1 F1 | LONO F1 | V1 short misses | LONO short misses | V1 false-alarm runs | LONO false-alarm runs |
|---|---:|---:|---:|---:|---:|---:|
| C reference | 0.72776 | 0.78703 | 83/190 | 85/190 | 253 | 190 |
| Fresh seeds, unchanged inputs | 0.72921 | 0.78720 | 80/190 | 86/190 | 247 | 183 |
| 90 inputs | 0.72618 | **0.79204** | 85/190 | 81/190 | 239 | 199 |
| Isolated-spike suppression | **0.72912** | 0.78690 | 80/190 | 85/190 | 247 | **185** |
| 64 epochs | 0.72810 | 0.78235 | 83/190 | 91/190 | 260 | 165 |

None shows a clear gain over C on both protocols. Fewer inputs raised LONO F1 by 0.00501 but lowered V1 and improved only three of ten LONO nights. The spike rule is nearly tied on pooled F1, reduced false-alarm runs slightly, and did not improve LONO short-event recall. The longer schedule underperformed C on LONO. The standalone fresh TCN conditions were also weaker than the ensemble on LONO. Per-night predictions and the machine-readable summary remain in the local git-ignored experiment cache. [Approach 32](https://github.com/Farfire/beacon-arousal-detection/blob/2c2d502/approaches/32_despiked_tcn_candidate/README.md) · [Training and replay code](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-12-13-despiked-tcn-candidate).

**Final-fit status.** A two-seed despiked candidate builder is committed, but no final model or CSV was generated: prod10, prod40 and prod80 all left immediate submissions pending, and Colab could not be controlled (`cgWindowNotFound`; browser access host unavailable). No Kaggle upload was made. Candidate C remains the public best at **0.75953**.
