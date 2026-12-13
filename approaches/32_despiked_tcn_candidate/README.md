# Approach 32: Isolated-spike suppression for the TCN ensemble

## Question

Can suppressing isolated amplitude spikes improve the current neural-only Kaggle candidate? The public reference is candidate C, which scored **0.75953**. This experiment is exploratory: it was selected after inspecting prior CV outputs, and its small local score differences do not prove an improvement.

## Method

Start from candidate C's five-seed BiGRU, TCN and 1D U-Net probability ensemble. Train two additional TCN seeds (5 and 6) on rank-Gauss normalized per-night inputs. For each of the 48 amplitude features, replace a center-second value when it differs from the adjacent-second midpoint by at least 3 normalized units and the two adjacent values differ by at most 0.5. Leave spectral features and sleep-stage indicators unchanged. Average the five existing and two additional TCN probabilities with weights 5:2, then average the three architecture probabilities equally.

Training and threshold selection use fit nights 0-7 and calibration nights 8-9; predict nights 10-14 without refitting. Select model checkpoints and the final cutoff on calibration labels only. The method is offline and uses one second of future signal for the suppression rule.

## Paired development result

The paired 104-fit TCN experiment (`5` seeds in the existing bank plus fresh seeds `5, 6`) compared the isolated-spike transform with unchanged input, a 90-feature subset, and a 64-epoch schedule. Results below are pooled development F1; all variants use the fixed V1 and LONO night splits.

| Variant | V1 F1 | LONO F1 | V1 short misses | LONO short misses | V1 false-alarm runs | LONO false-alarm runs |
|---|---:|---:|---:|---:|---:|---:|
| Candidate C reference | 0.72776 | 0.78703 | 83/190 | 85/190 | 253 | 190 |
| **Despiked TCN extension** | **0.72912** | 0.78690 | 80/190 | 85/190 | **247** | **185** |

The variant is effectively tied with C on pooled F1, not a local F1 win. It slightly reduces false-alarm runs in both protocols, leaves LONO short misses unchanged, and recovers three more V1 short events. Differences are within observed seed/protocol noise. No claim of robust improvement is made.

## Artifacts and status

- Training: `experiments/fullnight_despiked_candidate.py train`, launched by `experiments/fullnight_despiked_final.sbatch`.
- Candidate assembly: `experiments/fullnight_despiked_candidate.py submit`.
- CV summary and per-night predictions are kept in the ignored local `artifacts/neural-input-trial/evaluation/` folder.
- Final-fit candidate not generated: prod10, prod40 and prod80 had no immediately schedulable GPU, and Colab browser control failed (`cgWindowNotFound`; browser host unavailable). No Kaggle upload was made; candidate C remains the public best at 0.75953.
