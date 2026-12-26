"""Cache every member's calibrated log-odds per LONO/CV10/V1 fold (same steps as osf_eval.py)."""
import sys, pickle
sys.path.insert(0, 'experiments')
import calib_stabilization_eval as A, doctors_eval as D, numpy as np
from pathlib import Path
D.enable43(); proto = sys.argv[1]
base = Path('../beacon-opus-deep-research/artifacts/more_doctors/models'); osf = Path('artifacts/a45')
OSF = ['osf_frozen_tcn', 'osf_frozen_fuse', 'osf_ft_tcn', 'osf_ft_fuse']
Y = {r: A.load_y(r) for r in A.NIGHTS}; st = {r: A.load_stages(r) for r in A.NIGHTS}
folds = {} if proto == 'cv10' else {f['validation'][0]: f for f in A.load_protocol(proto)[0]['folds']}
oof = {m: {r: D.seed_mean(osf / f'cv10_fold{r}', m, 5, [r])[r] for r in A.NIGHTS} for m in OSF} if proto == 'cv10' else None
out = []
for val, cal, bank in D.fold_jobs(proto, base, 5, Y):
    nights = [*cal, *val]
    bank = {**bank, **(oof or {m: D.seed_mean(osf / f"{proto}_fold{folds[val[0]]['fold']}", m, 5, nights) for m in OSF})}
    yf = np.concatenate([Y[r] for r in (folds[val[0]]['fit'] if folds else cal)]); lpw = .5 * np.log((yf == 0).sum() / yf.sum())
    cy = np.concatenate([Y[r] for r in cal]); z = {}
    for m in bank:
        q = {r: A.safe_logit(bank[m][r]) - lpw for r in nights}
        t = D.fit_cal(cy, A.sigmoid(np.concatenate([q[r] for r in cal])), 'temp')[0]
        z[m] = {r: (v * t).astype(np.float32) for r, v in q.items()}
    out.append((val, cal, z))
pickle.dump(dict(folds=out, Y=Y, st={r: st[r] == A.WAKE_IDX for r in st}, PLUS=dict(D.PLUS43)), open(f'artifacts/plan_checks/{proto}.pkl', 'wb'))
