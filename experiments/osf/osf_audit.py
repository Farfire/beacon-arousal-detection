"""Independent recomputation of one Approach 45 mix, with no shared scoring code. Usage: osf_audit.py BASE_DIR OSF_DIR PROTO SHARE [seeds] [members]"""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calib_stabilization_eval as A  # only its loaders for labels, stages and the four oldest models
import doctors_eval as D
base, osf, proto, share = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], float(sys.argv[4])
n = int(sys.argv[5]) if len(sys.argv) > 5 else 5
mem = (sys.argv[6] if len(sys.argv) > 6 else 'osf_frozen_tcn,osf_frozen_fuse,osf_ft_tcn,osf_ft_fuse').split(',')
mem = [] if mem == ['none'] else mem
D.enable43(); raw = A.RAW
Y = {r: np.load(raw / f'target_{r}.npy').astype(int) for r in range(10)}
folds = json.loads((A.ROOT / 'configs' / {'v1': 'cv.json', 'lono': 'lono_v1.json'}[proto]).read_text())['folds']
tp = fp = fn = 0
for f, (val, cal, bank) in zip(folds, D.fold_jobs(proto, base, 5, Y)):
    assert val == f['validation'] and not set(f['fit']) & set(cal + val)
    bank = dict(bank)
    for m in mem:
        z = [np.load(osf / f"{proto}_fold{f['fold']}" / f'{m}_s{s}.npz') for s in range(n)]
        bank[m] = {r: sum(q[str(r)].astype(float) for q in z) / n for r in cal + val}
    w = {**{m: v * (1 - share) for m, v in D.PLUS43.items()}, **{m: share / max(len(mem), 1) for m in mem}}; assert abs(sum(w.values()) - 1) < 1e-9
    fy = np.concatenate([Y[r] for r in f['fit']]); shift = .5 * np.log((len(fy) - fy.sum()) / fy.sum()); cy = np.concatenate([Y[r] for r in cal])
    mix = {r: 0. for r in cal + val}
    for m, c in w.items():
        g = {r: np.log(np.clip(bank[m][r], 1e-6, 1 - 1e-6)) - np.log1p(-np.clip(bank[m][r], 1e-6, 1 - 1e-6)) - shift for r in cal + val}
        v = np.concatenate([g[r] for r in cal]); k = minimize_scalar(lambda k: np.mean(np.logaddexp(0, k * v) - cy * k * v), bounds=(.05, 10), method='bounded', options=dict(xatol=1e-8)).x
        for r in g: mix[r] = mix[r] + c * k * g[r]
    p = np.sort(1 / (1 + np.exp(-np.concatenate([mix[r] for r in cal]))))[::-1]
    t = p[np.argmax(2 * np.cumsum(p) / (np.arange(1, len(p) + 1) + p.sum()))]
    exact = t; grid = A.shared_grid_201(p); t = max(grid, key=lambda g: 2 * p[p >= g].sum() / ((p >= g).sum() + p.sum()))
    print(val, 'threshold exact', round(float(exact), 4), 'grid', round(float(t), 4))
    for r in val:
        h = (1 / (1 + np.exp(-mix[r])) >= t) & (A.load_stages(r) != A.WAKE_IDX)
        tp += (h & (Y[r] == 1)).sum(); fp += (h & (Y[r] == 0)).sum(); fn += (~h & (Y[r] == 1)).sum()
print(proto, share, 'independent F1', round(2 * tp / (2 * tp + fp + fn), 5))
