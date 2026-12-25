"""Approach 44, step 1: first-pass scores and proposals from the frozen A43_plus|prior+temp|logit|plugin mix.
Usage: boundary_base.py MODELS_DIR OUT_DIR. Writes base_{proto}.npz (logits per fold and night), proposals.json, and reproduces the published F1."""
import calib_stabilization_eval as A
import doctors_eval as D
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

TEST = range(10, 15)
W = D.PLUS43
WANT = {'v1': .80968, 'lono': .82979, 'cv10': .82661}


def segments(s, t, stages):
    return [[int(a), int(b)] for a, b in A.runs(((s >= t) & (stages != A.WAKE_IDX)).astype(np.int8))]


def calibrate(bank, cal_n, fit_n, Y):
    """Undo the training loss weight, then one temperature per model on calibration nights."""
    yf, cy = np.concatenate([Y[r] for r in fit_n]), np.concatenate([Y[r] for r in cal_n])
    lpw = .5 * np.log((yf == 0).sum() / yf.sum())
    k = {m: D.fit_cal(cy, A.sigmoid(A.safe_logit(np.concatenate([bank[m][r] for r in cal_n])) - lpw), 'temp')[0] for m in W}
    return lambda b, r: sum(w * k[m] * (A.safe_logit(b[m][r]) - lpw) for m, w in W.items())


def main():
    models, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    D.enable43()
    Y = {r: A.load_y(r) for r in A.NIGHTS}; st = {r: A.load_stages(r) for r in [*A.NIGHTS, *TEST]}
    props = {}
    for proto in WANT:
        fit_of = {} if proto == 'cv10' else {f['validation'][0]: f for f in A.load_protocol(proto)[0]['folds']}
        save, pred = {}, {}
        for i, (val, cal_n, bank) in enumerate(D.fold_jobs(proto, models, 5, Y)):
            fold = fit_of[val[0]]['fold'] if fit_of else val[0]
            go = calibrate(bank, cal_n, fit_of[val[0]]['fit'] if fit_of else cal_n, Y)
            z = {r: go(bank, r) for r in [*cal_n, *val]}
            t = A.calibrate_plugin_ef1(np.concatenate([A.sigmoid(z[r]) for r in cal_n]), np.concatenate([Y[r] for r in cal_n]))[0]
            for r in z:
                save[f'{fold}|{r}'] = z[r].astype(np.float32)
                if proto != 'cv10' or r in val:
                    props[f'{proto}|{fold}|{r}'] = segments(A.sigmoid(z[r]), t, st[r])
            save[f'{fold}|thr'] = t
            for r in val:
                pred[r] = (A.sigmoid(z[r]) >= t) & (st[r] != A.WAKE_IDX)
        f = f1_score(np.concatenate([Y[r] for r in A.NIGHTS]), np.concatenate([pred[r] for r in A.NIGHTS]))
        print(proto, round(f, 5), 'published', WANT[proto], flush=True); assert abs(f - WANT[proto]) < 6e-6
        np.savez_compressed(out / f'base_{proto}.npz', **save)
    # test nights: mean calibrated probability over the 10 CV10 fold models, exactly as in doctors_submit.py
    oof = {m: {r: D.seed_mean(models / f'cv10_fold{r}', m, 5, [r])[r] for r in A.NIGHTS} for m in W}
    go = calibrate(oof, list(A.NIGHTS), list(A.NIGHTS), Y)
    so = np.concatenate([A.sigmoid(go(oof, r)) for r in A.NIGHTS]); t = A.calibrate_plugin_ef1(so, np.concatenate([Y[r] for r in A.NIGHTS]))[0]
    s = {r: 0. for r in TEST}
    for k in range(10):
        b = {m: D.seed_mean(models / f'cv10_fold{k}', m, 5, TEST) for m in W}
        for r in TEST:
            s[r] = s[r] + A.sigmoid(go(b, r)) / 10
    np.savez_compressed(out / 'base_test.npz', thr=t, **{str(r): A.safe_logit(s[r]) for r in TEST}, **{f'oof{r}': go(oof, r) for r in A.NIGHTS})
    for r in TEST:
        props[f'test|{r}'] = segments(s[r], t, st[r])
    # proposals for the final fit's own blend: every labelled night scored out of fold, one shared threshold
    for r in A.NIGHTS:
        props[f'final|{r}'] = segments(A.sigmoid(go(oof, r)), t, st[r])
    (out / 'proposals.json').write_text(json.dumps(props))
    print({k: len(v) for k, v in props.items() if k[:4] in ('test', 'fina')})


if __name__ == '__main__':
    main()
