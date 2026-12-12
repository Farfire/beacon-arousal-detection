"""Final fit for a Kaggle candidate: fit nights 0-7, calibration nights 8-9, predict hidden test nights 10-14. No refit.

Usage: python fullnight_final.py OUT_DIR trees|neural|submit [MODEL CONFIG SEEDS]
  trees:  local V1 champion recipe (60,000 fit seconds, seed 42) -> calibration + test scores
  neural: one model/config (chosen from LONO calibration F1 only), SEEDS seeds -> calibration + test probabilities per checkpoint
  submit: per model choose the epoch on calibration F1, equal-average the 3 models, 0.5/0.5 with trees,
          threshold on nights 8-9 (201-quantile grid, >=), write submission.csv + manifest.json
"""
import sys, json, hashlib, time
from pathlib import Path
import numpy as np, pandas as pd
from fullnight_common import load_enriched, load_y, normalize_night, calibrate, metrics, RAW

FOLD = dict(fold=0, fit=list(range(8)), calibration=[8, 9], validation=[10, 11, 12, 13, 14])
SEED = 42


def trees(out):
    import fullnight_trees as T
    from catboost import CatBoostClassifier
    from sklearn.ensemble import HistGradientBoostingClassifier
    from scipy.ndimage import uniform_filter1d
    from threadpoolctl import threadpool_limits
    x = {r: T.multiscale_combined(r) for r in range(15)}; y = {r: load_y(r) for r in FOLD['fit']}
    X = np.concatenate([x[r] for r in FOLD['fit']]); Y = np.concatenate([y[r] for r in FOLD['fit']])
    idx = np.random.default_rng(SEED).choice(len(Y), 60000, replace=False)
    cat = CatBoostClassifier(**T.CAT, random_seed=SEED); hgb = HistGradientBoostingClassifier(**T.HGB, random_state=SEED)
    with threadpool_limits(limits=2):
        cat.fit(X[idx], Y[idx]); hgb.fit(X[idx], Y[idx])
        s = {f'champion_{r}': uniform_filter1d(.5 * cat.predict_proba(x[r])[:, 1] + .5 * hgb.predict_proba(x[r])[:, 1], 5, mode='nearest') for r in FOLD['calibration'] + FOLD['validation']}
    np.savez_compressed(out / 'trees.npz', **s)
    (out / 'trees.json').write_text(json.dumps(dict(fold=FOLD, seed=SEED, fit_sample_sha256=hashlib.sha256(idx.tobytes()).hexdigest(), hgb=T.HGB, catboost=T.CAT), indent=1))


def neural(out, model, cfg, seeds):
    import fullnight_neural as N
    m, n, L, pw, d = cfg.split(',')
    x = {r: normalize_night(load_enriched(r), n) for r in range(15)}  # per-night, label-free; no fitted statistics
    y = {r: load_y(r) for r in range(10)}; mask = {r: np.ones(len(y[r]), bool) for r in range(10)}
    for s in range(int(seeds)):
        spec = dict(norm=n, model=m, L=int(L), pos_weight=pw, dropout=float(d), weight_decay=1e-2, seed=1000 * SEED + s,
                    name=f'{m}_{n}_L{L}_pw{pw}_d{d}_s{s}')
        if (out / f"{spec['name']}.json").exists():
            continue
        res = N.train_one(spec, x, y, mask, FOLD, out)
        (out / f"{spec['name']}.json").write_text(json.dumps(res, indent=1)); print(spec['name'], res['runtime_seconds'], flush=True)


def submit(out):
    yc = np.concatenate([load_y(r) for r in FOLD['calibration']]); tb = np.load(out / 'trees.npz')
    chosen, parts = {}, []
    for m in ('gru', 'tcn', 'unet'):
        files = sorted(out.glob(f'{m}_*.json')); arrs = [np.load(f.with_suffix('.npz')) for f in files]
        avg = {k: np.mean([a[k] for a in arrs], 0) for k in arrs[0].files}
        epochs = sorted({int(k[1:].split('_')[0]) for k in avg})
        cal = {e: calibrate(yc, np.concatenate([avg[f'e{e}_{r}'] for r in FOLD['calibration']]))[1] for e in epochs}
        e = max(cal, key=cal.get); chosen[m] = dict(config=files[0].stem.rsplit('_s', 1)[0], seeds=len(files), epoch=e, cal_f1=cal[e])
        parts.append({r: avg[f'e{e}_{r}'] for r in FOLD['calibration'] + FOLD['validation']})
    score = {r: .5 * tb[f'champion_{r}'] + .5 * np.mean([p[r] for p in parts], 0) for r in FOLD['calibration'] + FOLD['validation']}
    cs = np.concatenate([score[r] for r in FOLD['calibration']]); t, cf = calibrate(yc, cs)
    sample = pd.read_csv(RAW / 'sample.csv')
    pred = pd.concat([pd.DataFrame({'identifier': r * 100000 + np.arange(len(score[r])), 'target': (score[r] >= t).astype(np.int8)}) for r in FOLD['validation']])
    sub = sample[['identifier']].merge(pred, on='identifier', how='left', validate='one_to_one', sort=False)
    assert sub.identifier.equals(sample.identifier) and len(sub) == 145260 and not sub.isna().any().any() and set(sub.target.unique()) <= {0, 1}
    p = out / 'submission.csv'; sub.to_csv(p, index=False)
    man = dict(candidate='champion_plus_neural_equal_rankgauss (final fit)', fold=FOLD, refit_after_calibration=False, threshold=t,
               calibration=metrics(yc, (cs >= t).astype(int), cs), neural=chosen, rows=len(sub), predicted_positive_seconds=int(sub.target.sum()),
               predicted_positive_rate=float(sub.target.mean()), submission_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
               created=time.strftime('%Y-%m-%d %H:%M %Z'), note='Calibration metrics are not held-out performance. Kaggle upload requires RULES.md checks.')
    (out / 'manifest.json').write_text(json.dumps(man, indent=1)); print(json.dumps(man, indent=1))


if __name__ == '__main__':
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    {'trees': lambda: trees(out), 'neural': lambda: neural(out, *sys.argv[3:6]), 'submit': lambda: submit(out)}[sys.argv[2]]()
