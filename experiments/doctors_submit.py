"""Build Kaggle CSVs from CV10 models. Usage: doctors_submit.py MODELS_DIR SPEC... ; SPEC is a doctors_eval variant or a doctors_calgrid key such as "A42_all|prior+temp|prob|plugin"; writes artifacts/kaggle_candidates_<date>/"""
import calib_stabilization_eval as A
import doctors_eval as D
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

TEST, SEEDS = range(10, 15), 5


WEIGHTS = {'A42_all': D.ALL42, 'A42_no_raw': D.NO_RAW, 'A40_control': D.CTRL_W, 'A43_aug': D.AUG43, 'A43_plus': D.PLUS43}


def line(y, p, mode):
    """(slope, bias) on the logit. prior: undo the sqrt(neg/pos) loss weight exactly; prior+temp: then fit a temperature."""
    if not mode.startswith('prior'):
        return D.fit_cal(y, p, mode)
    lpw = .5 * np.log((y == 0).sum() / y.sum())
    k = D.fit_cal(y, A.sigmoid(A.safe_logit(p) - lpw), 'temp')[0] if mode == 'prior+temp' else 1.
    return k, -k * lpw


def main():
    models, names = Path(sys.argv[1]), sys.argv[2:]
    D.enable43()
    out = A.MAIN / f"artifacts/kaggle_candidates_{time.strftime('%Y-%m-%d')}_a41"; out.mkdir(parents=True, exist_ok=True)
    Y = {r: A.load_y(r) for r in A.NIGHTS}
    y = np.concatenate([Y[r] for r in A.NIGHTS])
    sample = pd.read_csv(A.RAW / 'sample.csv')
    stages = {r: A.load_stages(r) for r in TEST}
    ident = np.concatenate([r * 100000 + np.arange(len(stages[r])) for r in TEST])
    assert len(sample) == 145260 and np.array_equal(sample.identifier, ident)
    for v in names:
        if '|' in v:
            wn, mode, ens, rule = v.split('|'); w = WEIGHTS[wn]
        else:
            w, mode, rule, sm = D.VARIANTS[v]; ens = 'prob'
            assert not sm
        oof = {m: {r: D.seed_mean(models / f'cv10_fold{r}', m, SEEDS, [r])[r] for r in A.NIGHTS} for m in w}
        cal = {m: line(y, np.concatenate([oof[m][r] for r in A.NIGHTS]), mode) for m in w}

        def score(bank, r):
            z = {m: cal[m][0] * A.safe_logit(bank[m][r]) + cal[m][1] for m in w}
            return sum(q * A.sigmoid(z[m]) for m, q in w.items()) if ens == 'prob' else A.sigmoid(sum(q * z[m] for m, q in w.items()))
        s_oof = np.concatenate([score(oof, r) for r in A.NIGHTS])
        # average the calibrated ensemble scores of the 10 fold models
        s = {r: np.zeros(len(stages[r])) for r in TEST}
        for k in range(10):
            test = {m: D.seed_mean(models / f'cv10_fold{k}', m, SEEDS, TEST) for m in w}
            for r in TEST:
                s[r] += score(test, r) / 10
        st = np.concatenate([s[r] for r in TEST])
        t = A.calibrate_plugin_ef1(st, np.zeros(len(st), int))[0] if rule == 'self' else D.threshold(y, s_oof, rule)
        pred = np.concatenate([((s[r] >= t) & (stages[r] != A.WAKE_IDX)).astype(int) for r in TEST])
        assert np.isfinite(st).all() and set(np.unique(pred)) == {0, 1}
        f = out / f"submission_{v.replace('|', '_').replace('+', '-')}_cv10.csv"
        pd.DataFrame({'identifier': ident, 'target': pred}).to_csv(f, index=False)
        chk = pd.read_csv(f); assert chk.shape == (145260, 2) and list(chk.columns) == list(sample.columns) and np.array_equal(chk.identifier, sample.identifier)
        man = dict(variant=v, file=str(f.relative_to(A.MAIN)), sha256=hashlib.sha256(f.read_bytes()).hexdigest(), threshold=t, positive_rate=float(pred.mean()),
                   oof_positive_rate=float((s_oof >= t).mean()), calibration={m: list(map(float, cal[m])) for m in w}, fit='10 CV10 folds x 5 seeds',
                   commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=A.ROOT, text=True).strip())
        f.with_suffix('.json').write_text(json.dumps(man, indent=1))
        print(json.dumps({k: man[k] for k in ('file', 'sha256', 'threshold', 'positive_rate', 'oof_positive_rate')}))


if __name__ == '__main__':
    main()
