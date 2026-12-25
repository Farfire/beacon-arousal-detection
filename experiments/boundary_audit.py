"""Approach 44 audit. Usage: boundary_audit.py BASE_DIR RUN_DIR. Recomputes the primary with separate code (labels and stages from the CSVs, plain loops)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
import calib_stabilization_eval as A  # only for the raw-data path
base, run = Path(sys.argv[1]), Path(sys.argv[2])
t = pd.read_csv(A.RAW / 'targets_train.csv'); Y = {r: g.sort_values('second').target.to_numpy() for r, g in t.groupby('record')}
h = pd.read_csv(A.RAW / 'hypnograms.csv').sort_values('start_s')
WAKE = {r: h[h.record == r].stage.to_numpy()[np.maximum(np.searchsorted(h[h.record == r].start_s.to_numpy(), np.arange(len(Y[r])), 'right') - 1, 0)] == 0 for r in Y}
props = json.loads((base / 'proposals.json').read_text()); out = {}
for proto, cfg in (('v1', 'cv.json'), ('lono', 'lono_v1.json'), ('cv10', 'cv10_v1.json')):
    B, pred, checks = np.load(base / f'base_{proto}.npz'), {}, 0
    for f in json.loads((ROOT / 'configs' / cfg).read_text())['folds']:
        k, val = f['fold'], f['validation']; cal = f['calibration'] or [r for r in range(10) if r != k]
        assert not set(f['fit']) & set(f['calibration'] + val)
        S = {}
        for r in cal + val:
            m = r if proto == 'cv10' else k  # corrector that never saw night r
            for s in range(5):
                j = json.loads((run / f'{proto}_fold{m}/s{s}.json').read_text()); assert r not in j['fold']['fit']; checks += 1
            Z = [np.load(run / f'{proto}_fold{m}/s{s}.npz') for s in range(5)]
            D = sum(z[f'{a}|{r}'][:, 0].astype(float) for z in Z for a in ('tcn_ft', 'gru_ft'))
            p1 = expit(B[f'{k}|{r}'].astype(float)); s2 = p1.copy(); best = np.full(len(p1), 99)
            for i, (a, b) in enumerate(props[f'{proto}|{m}|{r}']):
                st, en, c, top = D[i, 0] / D[i, 0].sum(), D[i, 1] / D[i, 1].sum(), Z[0][f'at|{r}'][i], p1[a:b].max()
                for q in range(max(0, a - 8), min(len(p1), b + 8)):
                    gap = a - q if q < a else q - b + 1 if q >= b else 0
                    if gap < best[q]:
                        best[q] = gap; s2[q] = top * st[:q - c + 1].sum() * en[q - c:].sum()
            S[r] = np.clip((p1 + s2) / 2, 1e-6, 1 - 1e-6)
        s = np.sort(np.concatenate([S[r] for r in cal])); grid = np.unique(np.quantile(s, np.linspace(0, 1, 201)))
        thr = max(grid, key=lambda g: 2 * s[s >= g].sum() / ((s >= g).sum() + s.sum()))
        for r in val:
            pred[r] = (S[r] >= thr) & ~WAKE[r]
    y, p = np.concatenate([Y[r] for r in range(10)]) == 1, np.concatenate([pred[r] for r in range(10)]); assert len(y) == 281520
    f1 = float(2 * (y & p).sum() / (y.sum() + p.sum())); rep = json.loads((ROOT / f'reports/boundary_refiner/summary_{proto}.json').read_text())['mix_all_p1']['f1']
    out[proto] = dict(recomputed=f1, reported=rep, seconds=len(y), leakage_checks=checks); print(proto, f1, rep, flush=True)
(ROOT / 'reports/boundary_refiner/audit.json').write_text(json.dumps(out, indent=1))
assert all(abs(v['recomputed'] - v['reported']) < 1e-4 for v in out.values()); print('PASS')
