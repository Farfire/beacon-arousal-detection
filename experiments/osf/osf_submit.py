"""Build Kaggle CSVs with OSF members from CV10 models. Usage: osf_submit.py BASE OSF NAME=SHARE:member,member:logit|prob ..."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calib_stabilization_eval as A
import doctors_eval as D
import doctors_submit as S
import hashlib
import json
import time
import numpy as np
import pandas as pd

D.enable43(); base, osf = Path(sys.argv[1]), Path(sys.argv[2]); TEST = range(10, 15); N = 5
out = A.MAIN / f"artifacts/kaggle_candidates_{time.strftime('%Y-%m-%d')}_a45"; out.mkdir(parents=True, exist_ok=True)
Y = {r: A.load_y(r) for r in A.NIGHTS}; y = np.concatenate([Y[r] for r in A.NIGHTS]); st = {r: A.load_stages(r) for r in TEST}
sample = pd.read_csv(A.RAW / 'sample.csv'); ident = np.concatenate([r * 100000 + np.arange(len(st[r])) for r in TEST]); assert np.array_equal(ident, sample.identifier)
for spec in sys.argv[3:]:
    name, rest = spec.split('='); q, ms, how = rest.split(':'); q, ms = float(q), [m for m in ms.split(',') if m]
    w = {**{m: v * (1 - q) for m, v in D.PLUS43.items()}, **{m: q / len(ms) for m in ms}}; w = {m: v for m, v in w.items() if v}
    where = lambda m: osf if m in ms else base
    bank = {m: {r: D.seed_mean(where(m) / f'cv10_fold{r}', m, N, [r])[r] for r in A.NIGHTS} for m in w}
    cal = {m: S.line(y, np.concatenate([bank[m][r] for r in A.NIGHTS]), 'prior+temp' if how == 'logit' else 'prior') for m in w}

    def score(b, r):
        z = {m: cal[m][0] * A.safe_logit(b[m][r]) + cal[m][1] for m in w}
        return A.sigmoid(sum(c * z[m] for m, c in w.items())) if how == 'logit' else sum(c * A.sigmoid(z[m]) for m, c in w.items())
    t = A.calibrate_plugin_ef1(np.concatenate([score(bank, r) for r in A.NIGHTS]), y)[0]
    s = {r: np.zeros(len(st[r])) for r in TEST}
    for k in range(10):
        tb = {m: D.seed_mean(where(m) / f'cv10_fold{k}', m, N, TEST) for m in w}
        for r in TEST:
            s[r] += score(tb, r) / 10
    pred = np.concatenate([((s[r] >= t) & (st[r] != A.WAKE_IDX)).astype(int) for r in TEST])
    f = out / f'submission_{name}.csv'; pd.DataFrame({'identifier': ident, 'target': pred}).to_csv(f, index=False)
    c = pd.read_csv(f); assert c.shape == (145260, 2) and np.array_equal(c.identifier, sample.identifier) and set(c.target.unique()) == {0, 1}
    print(name, hashlib.sha256(f.read_bytes()).hexdigest()[:12], 'thr', round(t, 4), 'positive', round(100 * pred.mean(), 3), '%', f)
