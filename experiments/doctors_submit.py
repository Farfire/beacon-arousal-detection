"""Build Kaggle CSVs from CV10 models. Usage: doctors_submit.py MODELS_DIR VARIANT... ; writes artifacts/kaggle_candidates_<date>/"""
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


def main():
    models, names = Path(sys.argv[1]), sys.argv[2:]
    if any(v.startswith('A42') for v in names):
        D.enable42()
    out = A.MAIN / f"artifacts/kaggle_candidates_{time.strftime('%Y-%m-%d')}_a41"; out.mkdir(parents=True, exist_ok=True)
    Y = {r: A.load_y(r) for r in A.NIGHTS}
    y = np.concatenate([Y[r] for r in A.NIGHTS])
    sample = pd.read_csv(A.RAW / 'sample.csv')
    stages = {r: A.load_stages(r) for r in TEST}
    ident = np.concatenate([r * 100000 + np.arange(len(stages[r])) for r in TEST])
    assert len(sample) == 145260 and np.array_equal(sample.identifier, ident)
    for v in names:
        w, mode, rule, sm = D.VARIANTS[v]
        oof = {m: {r: D.seed_mean(models / f'cv10_fold{r}', m, SEEDS, [r])[r] for r in A.NIGHTS} for m in w}
        test = {m: [D.seed_mean(models / f'cv10_fold{k}', m, SEEDS, TEST) for k in range(10)] for m in w}
        cal = {(m, mode): D.fit_cal(y, np.concatenate([oof[m][r] for r in A.NIGHTS]), mode) for m in w}
        s_oof = np.concatenate([D.score_night(oof, cal, w, mode, sm, r) for r in A.NIGHTS])
        # average calibrated ensemble scores of the 10 fold models
        s = {r: np.mean([D.score_night({m: test[m][k] for m in w}, cal, w, mode, sm, r) for k in range(10)], 0) for r in TEST}
        st = np.concatenate([s[r] for r in TEST])
        t = A.calibrate_plugin_ef1(st, np.zeros(len(st), int))[0] if rule == 'self' else D.threshold(y, s_oof, rule)
        pred = np.concatenate([((s[r] >= t) & (stages[r] != A.WAKE_IDX)).astype(int) for r in TEST])
        assert np.isfinite(st).all() and set(np.unique(pred)) == {0, 1}
        f = out / f'submission_{v}_cv10.csv'
        pd.DataFrame({'identifier': ident, 'target': pred}).to_csv(f, index=False)
        chk = pd.read_csv(f); assert chk.shape == (145260, 2) and list(chk.columns) == list(sample.columns) and np.array_equal(chk.identifier, sample.identifier)
        man = dict(variant=v, file=str(f.relative_to(A.MAIN)), sha256=hashlib.sha256(f.read_bytes()).hexdigest(), threshold=t, positive_rate=float(pred.mean()),
                   oof_positive_rate=float((s_oof >= t).mean()), calibration={m: list(map(float, cal[m, mode])) for m in w}, fit='10 CV10 folds x 5 seeds',
                   commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=A.ROOT, text=True).strip())
        f.with_suffix('.json').write_text(json.dumps(man, indent=1))
        print(json.dumps({k: man[k] for k in ('file', 'sha256', 'threshold', 'positive_rate', 'oof_positive_rate')}))


if __name__ == '__main__':
    main()
