"""Independent audit of Approach 41: labels from targets_train.csv, own F1/AP code, fold and completeness checks. Usage: doctors_audit.py MODELS_DIR"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MAIN = Path(subprocess.check_output(['git', 'rev-parse', '--path-format=absolute', '--git-common-dir'], cwd=ROOT, text=True).strip()).parent
RAW = next(MAIN.glob('beacon-bio*'))
NEW = ('gru_o15', 'unet_o15bn', 'conformer_o15', 'sub4_tcn', 'sub4_gru')
OLD = ('gru_c', 'tcn_o15', 'tcn_o5_15', 'unet_c')


def f1(y, p):
    tp = int((y & p).sum()); return 2 * tp / int(y.sum() + p.sum())


def ap(y, s):
    o = np.argsort(-s, kind='stable'); y, s = y[o], s[o]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]  # group ties
    tp = np.cumsum(y)[last]; rec = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0, rec]) * tp / (last + 1)))


def main():
    models, a42, a43 = Path(sys.argv[1]), '--a42' in sys.argv, '--a43' in sys.argv
    tag = '_42' if a42 else '_43' if a43 else ''
    members = ('fuse4_tcn', 'fuse4_gru', 'fuse4_tcn_aug', 'raw_tcn') if a42 else ('tcn_o15_aug', 'sub4_tcn_aug', 'fuse4_tcn_aug30', 'fuse4_gru_aug') if a43 else NEW  # the Approach 41 members have their own audit
    t = pd.read_csv(RAW / 'targets_train.csv')
    Y = {r: g.sort_values('second').target.to_numpy().astype(np.int64) for r, g in t.groupby('record')}
    assert sum(map(len, Y.values())) == 281520 and sorted(Y) == list(range(10))
    summary = json.loads((ROOT / 'reports/more_doctors/summary' f'{tag}.json').read_text())
    n, hashes = 0, set()
    for proto, cfg in (('v1', 'cv'), ('lono', 'lono_v1'), ('cv10', 'cv10_v1')):
        folds = json.loads((ROOT / f'configs/{cfg}.json').read_text())['folds']
        assert sorted(r for f in folds for r in f['validation']) == list(range(10))
        for f in folds:
            assert not set(f['fit']) & set(f['calibration'] + f['validation'])
            for m in members + (OLD if proto == 'cv10' and not tag else ()):
                for s in range(5):
                    p = models / f"{proto}_fold{f['fold']}/{m}_s{s}"
                    j = json.loads(Path(f'{p}.json').read_text()); hashes.add(j['source_sha256']); n += 1
                    assert j['fold'] == f and j['epochs'] == 32 and j['seed_idx'] == s and j['model'] == m
                    z = np.load(f'{p}.npz')
                    assert set(z.files) == {str(r) for r in f['calibration'] + f['validation'] + list(range(10, 15))}
                    assert all(np.isfinite(z[k]).all() and z[k].min() >= 0 and z[k].max() <= 1 for k in z.files)
    worst = 0.
    for proto, res in summary['protocols'].items():
        z = np.load(ROOT / f'artifacts/more_doctors/preds/{proto}{tag}.npz')
        y = np.concatenate([Y[r] for r in range(10)])
        for v, m in res.items():
            p, s = (np.concatenate([z[f'{k}|{v}|{r}'] for r in range(10)]).astype(t_) for k, t_ in (('pred', np.int64), ('score', float)))
            assert len(p) == len(y) == 281520
            worst = max(worst, abs(f1(y, p) - m['f1']), abs(ap(y, s) - m['average_precision']),
                        *(abs(f1(Y[r], z[f'pred|{v}|{r}'].astype(np.int64)) - m['per_night'][str(r)]) for r in range(10)))
    assert worst < 1e-9 and len(hashes) == 1
    out = dict(passed=True, fits_checked=n, max_metric_difference=worst, seconds=281520, trainer_sha256=hashes.pop())
    (ROOT / f'reports/more_doctors/audit{tag}.json').write_text(json.dumps(out, indent=1)); print(out)


if __name__ == '__main__':
    main()
