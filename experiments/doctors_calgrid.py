"""Exploratory calibration grid on the Approach 42 ensemble. Usage: doctors_calgrid.py MODELS_DIR PROTO [--a43]
prior = subtract log(pos_weight) from each model's logit (exact undo of the weighted loss, no fitting)."""
import calib_stabilization_eval as A
import doctors_eval as D
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score

WEIGHTS = {'A42_all': D.ALL42, 'A42_no_raw': D.NO_RAW, 'A40_control': D.CTRL_W}
TAG = ''
if '--a43' in sys.argv:  # Approach 43 members
    D.enable43(); TAG = '43_'
    WEIGHTS = {'A43_aug': D.AUG43, 'A43_plus': D.PLUS43, 'A42_all': D.ALL42}
else:
    D.enable42()


def main():
    models, proto = Path(sys.argv[1]), sys.argv[2]
    Y = {r: A.load_y(r) for r in A.NIGHTS}; st = {r: A.load_stages(r) for r in A.NIGHTS}
    folds = {} if proto == 'cv10' else {f['validation'][0]: f for f in A.load_protocol(proto)[0]['folds']}
    P, S = {}, {}
    for val, cal_n, bank in D.fold_jobs(proto, models, 5, Y):
        fit = folds[val[0]]['fit'] if folds else cal_n
        y_fit = np.concatenate([Y[r] for r in fit]); lpw = .5 * np.log((y_fit == 0).sum() / y_fit.sum())
        cy = np.concatenate([Y[r] for r in cal_n]); nights = [*cal_n, *val]
        z0 = {m: {r: A.safe_logit(bank[m][r]) for r in nights} for m in bank}
        zs = {'temp': {}, 'platt': {}, 'prior': {}, 'prior+temp': {}}
        for m in bank:
            c = np.concatenate([bank[m][r] for r in cal_n]); cp = A.sigmoid(A.safe_logit(c) - lpw)
            t, (a, b), tp = D.fit_cal(cy, c, 'temp')[0], D.fit_cal(cy, c, 'platt'), D.fit_cal(cy, cp, 'temp')[0]
            for k, f in (('temp', lambda z: z * t), ('platt', lambda z: a * z + b), ('prior', lambda z: z - lpw), ('prior+temp', lambda z: (z - lpw) * tp)):
                zs[k][m] = {r: f(z0[m][r]) for r in nights}
        for wn, w in WEIGHTS.items():
            for k in zs:
                for ens in ('prob', 'logit'):
                    s = {r: (sum(q * A.sigmoid(zs[k][m][r]) for m, q in w.items()) if ens == 'prob' else A.sigmoid(sum(q * zs[k][m][r] for m, q in w.items()))) for r in nights}
                    cs = np.concatenate([s[r] for r in cal_n])
                    for rule in ('plugin', 'plateau99', 'self', 'fixed.5F'):
                        thr = {'plugin': lambda: A.calibrate_plugin_ef1(cs, cy)[0], 'plateau99': lambda: A.calibrate_plateau99(cy, cs)[0],
                               'self': lambda: A.calibrate_plugin_ef1(np.concatenate([s[r] for r in val]), np.concatenate([Y[r] for r in val]))[0], 'fixed.5F': lambda: .41}[rule]()
                        for r in val:
                            aw = st[r] == A.WAKE_IDX; P.setdefault((wn, k, ens, rule), {})[r] = (s[r] >= thr) & ~aw; S.setdefault((wn, k, ens), {})[r] = np.where(aw, 0, s[r])
    y = np.concatenate([Y[r] for r in A.NIGHTS]); out = {}
    ap = {k: average_precision_score(y, np.concatenate([v[r] for r in A.NIGHTS])) for k, v in S.items()}
    for k, v in P.items():
        out['|'.join(k)] = dict(f1=f1_score(y, np.concatenate([v[r] for r in A.NIGHTS])), ap=ap[k[:3]], nights=[round(f1_score(Y[r], v[r]), 4) for r in A.NIGHTS])
    (A.ROOT / f'reports/more_doctors/calgrid_{TAG}{proto}.json').write_text(json.dumps(out, indent=0))


if __name__ == '__main__':
    main()
