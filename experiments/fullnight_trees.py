"""Matched tree baseline (V1 local champion: HGB + CatBoost depth6, equal weight, 5-s mean) for one protocol fold.

Usage: python fullnight_trees.py {v1|lono} FOLD OUTDIR
Features, model parameters, 60,000-second sample and smoothing are copied from
experiment/2026-11-15-normalized-catboost (multiscale.py, normalized_catboost*.py).
"""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[k] = '2'
import sys, json, time, hashlib, platform
from pathlib import Path
import numpy as np, sklearn, catboost, scipy
from scipy.ndimage import uniform_filter1d
from sklearn.ensemble import HistGradientBoostingClassifier
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits
from fullnight_common import load_enriched, load_y, load_protocol, v1_fit_sample, NIGHTS

HGB = dict(loss='log_loss', learning_rate=.065, max_iter=200, max_leaf_nodes=31, min_samples_leaf=35,
           l2_regularization=3., max_bins=127, early_stopping=False, class_weight='balanced')
CAT = dict(loss_function='Logloss', auto_class_weights='Balanced', l2_leaf_reg=3., thread_count=2, verbose=False,
           allow_writing_files=False, task_type='CPU', iterations=600, depth=6, learning_rate=.06)


def robust_night(x):
    med = np.median(x, axis=0); lo, hi = np.quantile(x, [.25, .75], axis=0)
    return np.clip((x - med) / np.maximum(hi - lo, .05), -12, 12).astype(np.float32)


def exclusive_past(x, s):
    pad = np.concatenate([np.repeat(x[:1], s, axis=0), x])
    cs = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(pad, axis=0, dtype=np.float64)])
    return ((cs[s:-1] - cs[:-s - 1]) / s).astype(np.float32)


def grouped(x):
    v = x.reshape(len(x), 12, 10)
    return np.column_stack([v[:, :8, :].mean(axis=1), v[:, 8:10, 0].mean(axis=1), v[:, 8:10, 3].mean(axis=1), v[:, 10, :4]]).astype(np.float32)


def multiscale_combined(r):
    base = load_enriched(r); raw = base[:, :120]; norm = robust_night(raw); g = grouped(norm)
    pieces = [norm, base[:, 120:126], raw]
    for s in (5, 15, 30, 60):
        past = exclusive_past(g, s); fut = exclusive_past(g[::-1], s)[::-1]
        pieces += [past, fut, g - past, g - fut]
    out = np.column_stack(pieces).astype(np.float32)
    assert out.shape == (len(base), 502) and np.isfinite(out).all()
    return out


def main():
    proto, fold_id, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    cfg, sha = load_protocol(proto)
    fold = cfg['folds'][fold_id]; seed = cfg['seed'] + fold['fold']
    out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    x = {r: multiscale_combined(r) for r in NIGHTS}; y = {r: load_y(r) for r in NIGHTS}
    X = np.concatenate([x[r] for r in fold['fit']]); Y = np.concatenate([y[r] for r in fold['fit']])
    idx = v1_fit_sample(fold, seed, {r: len(y[r]) for r in NIGHTS})
    if os.environ.get('BEACON_TREE_ALLFIT') == '1':  # follow-up: every fit second, to match the LONO neural data budget
        idx = np.arange(len(Y))
    hgb = HistGradientBoostingClassifier(**HGB, random_state=seed); cat = CatBoostClassifier(**CAT, random_seed=seed)
    with threadpool_limits(limits=2):
        cat.fit(X[idx], Y[idx]); hgb.fit(X[idx], Y[idx])
    scores = {}
    for r in fold['calibration'] + fold['validation']:
        with threadpool_limits(limits=2):
            pc, ph = cat.predict_proba(x[r])[:, 1], hgb.predict_proba(x[r])[:, 1]
        scores[f'catboost_{r}'] = uniform_filter1d(pc, 5, mode='nearest')
        scores[f'hgb_{r}'] = uniform_filter1d(ph, 5, mode='nearest')
        scores[f'champion_{r}'] = uniform_filter1d(.5 * pc + .5 * ph, 5, mode='nearest')
    np.savez_compressed(out / f'trees_{proto}_fold{fold_id}.npz', **scores)
    meta = dict(protocol=proto, protocol_sha256=sha, fold=fold, seed=seed, fit_sample_seconds=int(len(idx)),
                fit_sample_sha256=hashlib.sha256(idx.tobytes()).hexdigest(), hgb=HGB, catboost=CAT,
                features='multiscale_v1_combined 502 (per-night label-free median/IQR + raw + past/future 5/15/30/60 s grouped context + stage one-hot)',
                smoothing='5-s centered mean on each model and on the 0.5/0.5 champion average',
                runtime_seconds=round(time.time() - t0, 1),
                versions=dict(python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__, catboost=catboost.__version__, scipy=scipy.__version__),
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out / f'trees_{proto}_fold{fold_id}.json').write_text(json.dumps(meta, indent=1))
    print('done', proto, fold_id, meta['runtime_seconds'], flush=True)


if __name__ == '__main__':
    main()
