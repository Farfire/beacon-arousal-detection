"""Second-stage boundary refiner on the models' calibrated logits (+-8 s). Usage: doctors_stack.py MODELS_DIR PROTO SEEDS
Strict on lono/v1 (fits on that fold's calibration nights only); cross-fitted on cv10 (fits on the other nights' out-of-fold scores)."""
import calib_stabilization_eval as A
import doctors_eval as D
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score

LAGS = range(-8, 9)


def feats(cols):
    z = np.column_stack(cols); n = len(z)
    return np.column_stack([z[np.clip(np.arange(n) + l, 0, n - 1)] for l in LAGS])


def main():
    models, proto, seeds = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    Y = {r: A.load_y(r) for r in A.NIGHTS}; st = {r: A.load_stages(r) for r in A.NIGHTS}
    names = D.OLD + D.NEW
    out = {k: {} for k in ('mean', 'mean_platt', 'logreg', 'hgb', 'hgb+logreg')}; pred = {k: {} for k in out}
    for val, cal_n, bank in D.fold_jobs(proto, models, seeds, Y):
        cy = np.concatenate([Y[r] for r in cal_n])
        cal = {(m, 'temp'): D.fit_cal(cy, np.concatenate([bank[m][r] for r in cal_n]), 'temp') for m in names}
        z = {r: [cal[m, 'temp'][0] * A.safe_logit(bank[m][r]) for m in names] for r in [*cal_n, *val]}
        s = {r: D.score_night(bank, cal, D.ALL, 'temp', False, r) for r in z}
        X = {r: feats([A.safe_logit(s[r])] + z[r]) for r in z}
        keep = {r: s[r] > .01 for r in z}  # skip near-certain negatives when fitting; they keep the mean score
        a, b = D.fit_cal(cy, np.concatenate([s[r] for r in cal_n]), 'platt')

        def fit(nights):
            x, y = np.concatenate([X[r][keep[r]] for r in nights]), np.concatenate([Y[r][keep[r]] for r in nights])
            mu, sd = x.mean(0), x.std(0)
            h = HistGradientBoostingClassifier(max_iter=120, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=60, l2_regularization=5, max_features=.3, random_state=0).fit(x, y)
            l = LogisticRegression(C=.003, max_iter=300).fit((x - mu) / sd, y)
            def go(r):
                q = {'hgb': s[r] * .5, 'logreg': s[r] * .5}
                q['hgb'][keep[r]] = h.predict_proba(X[r][keep[r]])[:, 1]; q['logreg'][keep[r]] = l.predict_proba((X[r][keep[r]] - mu) / sd)[:, 1]
                return {**q, 'hgb+logreg': (q['hgb'] + q['logreg']) / 2, 'mean': s[r], 'mean_platt': A.sigmoid(a * A.safe_logit(s[r]) + b)}
            return go
        full = fit(cal_n)
        # threshold on scores of calibration nights left out of the stacker fit (when there are at least 2)
        thr_s = {}
        if len(cal_n) > 1:
            parts = [cal_n[i::min(3, len(cal_n))] for i in range(min(3, len(cal_n)))]
            for p in parts:
                g = fit([r for r in cal_n if r not in p]); thr_s.update({r: g(r) for r in p})
        else:
            thr_s = {r: full(r) for r in cal_n}
        for k in out:
            t = A.calibrate_plugin_ef1(np.concatenate([thr_s[r][k] for r in cal_n]), cy)[0]
            for r in val:
                q = full(r)[k]; out[k][r] = np.where(st[r] == A.WAKE_IDX, 0, q); pred[k][r] = (out[k][r] >= t).astype(int)
    y = np.concatenate([Y[r] for r in A.NIGHTS])
    res = {}
    for k in out:
        p, q = (np.concatenate([d[k][r] for r in A.NIGHTS]) for d in (pred, out)); m = A.metrics(y, p, q)
        res[k] = dict(m, per_night={r: float(f1_score(Y[r], pred[k][r])) for r in A.NIGHTS})
        print(proto, f"{k:12s} F1 {m['f1']:.5f} P {m['precision']:.4f} R {m['recall']:.4f} AP {m['average_precision']:.5f}", [round(v, 3) for v in res[k]['per_night'].values()], flush=True)
    (A.ROOT / f'artifacts/more_doctors/stack_{proto}_s{seeds}.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
