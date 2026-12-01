# 28 · Bounded temporal neural models (BiTCN and BiGRU) on multiscale V1 features

**Date:** 2026-12-01 · **Branch:** [`experiment/2026-12-01-temporal-multiscale`](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-12-01-temporal-multiscale)  
**Result:** pooled development F1 0.7353 (`blend_champ_bitcn502`, primary), standalone BiTCN 0.6994 (`bitcn_multiscale_382_norm`), AP 0.8518 (`blend_champ_bigru502`) · **Kaggle public F1:** not submitted  
**Status:** Dropped (negative on thresholded F1; positive ranking AP gain)

## What was tested
Test whether non-causal residual dilated 1D convolutions (BiTCN) and a 2-layer bidirectional GRU (BiGRU) over per-night normalized `multiscale_v1` features recover neural performance over the earlier causal 46-feature Conv1D (`0.5228`) and improve the V1 tree champions in fixed equal-weight (`0.5/0.5`) probability blends.

## Method
Trained 3 neural architectures across all 3 V1 folds strictly on the exact 60,000 sampled center targets per fold using chunked masked `BCEWithLogitsLoss(pos_weight=neg/pos)` (512 s core chunks + 64 s edge-replicated halo, per-timestep `LayerNorm`, 25 epochs, AdamW + cosine schedule, 2 CPU threads, zero validation early stopping). All 3 matched V1 tree controls reproduced historical pooled F1 exactly (`0.743295`, `0.741658`, `0.747288`).

## Validation protocol
`configs/cv.json` (V1): 3 folds split by whole night, 60,000 uniformly sampled fit seconds per fold, one calibration night per fold for the 201-quantile `>=` cutoff, all 10 labelled nights validated exactly once (281,520 seconds), seed `42+fold`, 2 CPU threads. Offline per-night label-free median/IQR normalization and non-causal sequence context within each recording.

## Score and decision
Standalone BiTCN reached **0.6994** (`382` normalized-only features) and **0.6922** (`502` combined features), a **+0.1766** recovery over `conv46_causal31_e12` (`0.5228`). All five tree+neural blends exceeded the local champion's average precision (`0.8463` → up to **0.8518** for `blend_champ_bigru502`), showing genuine ranking complementarity. However, 25-epoch overfitting on 5–6 fit nights (loss `0.025–0.051` under `pos_weight ≈ 35`) saturated probabilities near 0/1, causing 40–80× calibration-threshold swings (`0.012–0.983`) and lowering primary pooled F1 to **0.7353** (`-0.0120` vs local champion). Not promoted; zero submissions.

## Scripts and results
- [experiments/temporal_multiscale.py on branch](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-12-01-temporal-multiscale/experiments/temporal_multiscale.py)
- [experiments/temporal_multiscale_audit.py on branch](https://github.com/Farfire/beacon-arousal-detection/tree/experiment/2026-12-01-temporal-multiscale/experiments/temporal_multiscale_audit.py)
- Aggregate report: [`reports/temporal_multiscale/RESULTS.md`](../../reports/temporal_multiscale/RESULTS.md) · Audit: [`reports/temporal_multiscale/audit.json`](../../reports/temporal_multiscale/audit.json)
- Registry entry: [`reports/research_index.json`](../../reports/research_index.json)

Index of all approaches: [EXPERIMENTS.md](../../EXPERIMENTS.md)
