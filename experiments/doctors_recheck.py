"""Independent recomputation of A43_plus|prior+temp|logit|plugin. Usage: doctors_recheck.py MODELS_DIR. No code shared with the evaluator
except the frozen Approach 40 loader for the archived banks of the four old models."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

import calib_stabilization_eval as A  # archived banks only

M, RAW = Path(sys.argv[1]), A.RAW
t = pd.read_csv(RAW / 'targets_train.csv'); Y = {r: g.sort_values('second').target.to_numpy() for r, g in t.groupby('record')}
h = pd.read_csv(RAW / 'hypnograms.csv').sort_values('start_s')
WAKE = {r: h[h.record == r].stage.to_numpy()[np.maximum(np.searchsorted(h[h.record == r].start_s.to_numpy(), np.arange(len(Y[r])), 'right') - 1, 0)] == 0 for r in Y}
W = dict.fromkeys(('tcn_o15_aug', 'sub4_tcn_aug', 'fuse4_tcn_aug30', 'fuse4_gru_aug'), .1)
W |= {'fuse4_tcn_aug': .1 + 1 / 42, 'fuse4_tcn': 1 / 42, 'fuse4_gru': 1 / 42, 'conformer_o15': 1 / 14, 'raw_tcn': 1 / 14}
W |= dict.fromkeys(('gru_c', 'gru_o15', 'tcn_o15', 'tcn_o5_15', 'unet_c', 'unet_o15bn', 'sub4_tcn', 'sub4_gru'), 1 / 28)
assert abs(sum(W.values()) - 1) < 1e-12


def run(proto, path, target):
    pred = {}
    for f in json.loads((A.ROOT / 'configs' / path).read_text())['folds']:
        c, a, b = A.load_fold_banks(proto, f, Y); old = {'gru_c': c['gru'], 'unet_c': c['unet'], 'tcn_o15': a, 'tcn_o5_15': b}
        cal, val = f['calibration'], f['validation']; yc = np.concatenate([Y[r] for r in cal]); yf = np.concatenate([Y[r] for r in f['fit']])
        shift = np.log(np.sqrt((1 - yf.mean()) / yf.mean())); z = {r: 0. for r in cal + val}
        for m, w in W.items():
            p = old.get(m) or {r: np.mean([np.load(M / f"{proto}_fold{f['fold']}/{m}_s{s}.npz")[str(r)].astype(float) for s in range(5)], 0) for r in cal + val}
            # undo clip-then-shift exactly as defined: logit, minus log weight, then the maximum-likelihood slope
            q = {r: np.clip(expit(logit(np.clip(p[r], 1e-6, 1 - 1e-6)) - shift), 1e-6, 1 - 1e-6) for r in p}
            zc = logit(np.concatenate([q[r] for r in cal])); slope = brentq(lambda k: np.mean((expit(k * zc) - yc) * zc), .2, 4)
            for r in z:
                z[r] = z[r] + w * slope * (logit(np.clip(p[r], 1e-6, 1 - 1e-6)) - shift)
        s = np.sort(expit(np.concatenate([z[r] for r in cal]))); grid = np.unique(np.quantile(s, np.linspace(0, 1, 201)))
        thr = max(grid, key=lambda g: 2 * s[s >= g].sum() / ((s >= g).sum() + s.sum()))
        for r in val:
            pred[r] = (expit(z[r]) >= thr) & ~WAKE[r]
    y, p = np.concatenate([Y[r] for r in range(10)]) == 1, np.concatenate([pred[r] for r in range(10)])
    f1 = 2 * (y & p).sum() / (y.sum() + p.sum()); print(proto, 'recomputed', f1, 'reported', target, flush=True)
    return dict(recomputed=float(f1), reported=target, seconds=int(len(y)))


out = {p: run(p, c, json.loads((A.ROOT / f'reports/more_doctors/calgrid_43_{p}.json').read_text())['A43_plus|prior+temp|logit|plugin']['f1']) for p, c in (('v1', 'cv.json'), ('lono', 'lono_v1.json'))}
assert all(abs(v['recomputed'] - v['reported']) < 1e-4 for v in out.values())
(A.ROOT / 'reports/more_doctors/recheck_43.json').write_text(json.dumps(out, indent=1))
