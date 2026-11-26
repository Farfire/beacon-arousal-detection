"""Independent metric/coverage audit of recovered continuous results; no training."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '2'

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()


def counts(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    return np.array([np.sum(y & p), np.sum(~y & p), np.sum(y & ~p)], dtype=np.int64)


def scores(c):
    tp, fp, fn = map(int, c)
    return dict(f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                precision=tp/(tp+fp) if tp+fp else 0., recall=tp/(tp+fn) if tp+fn else 0.)


def compare(frame, expected):
    result = scores(counts(frame.target, frame.prediction))
    for k, v in result.items():
        assert abs(expected[k]-v) < 1e-12, (k, expected[k], v)
    assert expected['seconds'] == len(frame)
    assert expected['positive_seconds'] == int(frame.target.sum())
    assert expected['predicted_positive_seconds'] == int(frame.prediction.sum())
    if 'average_precision' in expected:
        assert abs(expected['average_precision']-average_precision_score(frame.target, frame.score)) < 1e-12
    return result


def metric_files(directory, ys, cv):
    out = []
    expected_record = np.repeat(np.arange(10), [len(ys[r]) for r in range(10)])
    expected_second = np.concatenate([np.arange(len(ys[r])) for r in range(10)])
    expected_target = np.concatenate([ys[r] for r in range(10)])
    for path in sorted(directory.glob('*.json')):
        data = json.loads(path.read_text())
        predfile = path.with_name(path.stem+'_predictions.csv')
        if not isinstance(data, dict) or 'pooled' not in data or not predfile.exists():
            continue
        frame = pd.read_csv(predfile, float_precision='round_trip').sort_values(['record', 'second'])
        assert np.array_equal(frame.record, expected_record), path
        assert np.array_equal(frame.second, expected_second), path
        assert np.array_equal(frame.target, expected_target), path
        assert np.isfinite(frame[['score', 'prediction', 'threshold']]).all().all()
        assert set(frame.prediction.unique()) <= {0, 1}
        assert np.array_equal(frame.prediction, (frame.score >= frame.threshold).astype(int)), path
        pooled = compare(frame, data['pooled'])
        by_night = {str(r): compare(f, data['per_night'][str(r)]) for r, f in frame.groupby('record')}
        folds = []
        for fold in cv['folds']:
            k = fold['fold']
            f = frame[frame.fold == k]
            assert set(f.record.unique()) == set(fold['validation'])
            assert not (set(fold['fit']) & set(fold['calibration']+fold['validation']))
            recorded = next(x for x in data['folds'] if x['fold'] == k)
            folds.append(compare(f, recorded))
        out.append(dict(name=path.stem, pooled=pooled, folds=folds, per_night=by_night,
                        aggregate_sha256=sha(path), prediction_sha256=sha(predfile)))
    return out


def inner_checks(root, cv, ys):
    rows, replayed = [], 0
    for f in cv['folds']:
        folder = root/'grid'/f"fold{f['fold']}"
        for p in sorted(folder.glob('*__*.json')):
            d = json.loads(p.read_text())
            archives = {}
            assert d['status'] == 'complete'
            assert d['fold'] == f['fold'] and len(d['inner']) == 3
            for i, entry in enumerate(d['inner']):
                split = entry['split']
                assert set(split['fit']+split['calibration']+split['validation']) == set(f['fit'])
                assert len(set(split['fit']+split['calibration']+split['validation'])) == len(f['fit'])
                n = sum(len(ys[r]) for r in split['fit'])
                idx = np.random.default_rng(split['seed']).choice(n, min(60000, n), replace=False)
                assert hashlib.sha256(idx.tobytes()).hexdigest() == entry['sample_sha']
                target = np.concatenate([ys[r] for r in split['fit']])[idx]
                assert entry['fit_sample_seconds'] == len(idx)
                assert entry['fit_positive_seconds'] == int(target.sum())
                saved = p.with_name(p.stem+f'_inner{i}.npz')
                if saved.exists():
                    c, v = split['calibration'][0], split['validation'][0]
                    with np.load(saved) as arrays:
                        cs, vs = arrays[str(c)], arrays[str(v)]
                    assert np.isfinite(cs).all() and np.isfinite(vs).all()
                    archives[saved.name] = sha(saved)
                    assert len(cs) == len(ys[c]) and len(vs) == len(ys[v])
                    grid = np.unique(np.quantile(cs, np.linspace(0, 1, 201)))
                    values = [scores(counts(ys[c], cs >= t))['f1'] for t in grid]
                    cut = grid[np.argmax(values)]
                    assert cut == entry['cutoff']
                    assert abs(scores(counts(ys[v], vs >= cut))['f1']-entry['transferred_f1']) < 1e-12
                    assert abs(average_precision_score(ys[v], vs)-entry['average_precision']) < 1e-12
                    replayed += 1
            assert abs(d['inner_mean_ap']-np.mean([x['average_precision'] for x in d['inner']])) < 1e-12
            rows.append(dict(fold=f['fold'], name=p.stem, sha256=sha(p), score_archive_sha256=archives))
    return dict(cells=len(rows), inner_fits=sum(3 for _ in rows), replayed_inner_score_pairs=replayed,
                inherited_inner_score_pairs_unavailable=len(rows)*3-replayed, manifest=rows)


def label_budget(cv, ys, proxy_root=None):
    budgets = []
    for fold in cv['folds']:
        nights = fold['fit']
        offsets = np.r_[0, np.cumsum([len(ys[r]) for r in nights])]
        original = np.random.default_rng(cv['seed']+fold['fold']).choice(offsets[-1], 60000, replace=False)
        selected = {r: np.zeros(len(ys[r]), bool) for r in nights}
        for r, a, b in zip(nights, offsets[:-1], offsets[1:]):
            selected[r][original[(original >= a) & (original < b)]-a] = True
        used = {r: x.copy() for r, x in selected.items()}
        for omitted in nights:
            fit = [r for r in nights if r != omitted]
            edges = np.r_[0, np.cumsum([len(ys[r]) for r in fit])]
            idx = np.random.default_rng(5100+100*fold['fold']+omitted).choice(edges[-1], min(60000, edges[-1]), replace=False)
            if proxy_root is not None:
                with np.load(proxy_root/f"proxy_{fold['fold']}_{omitted}.npz") as saved:
                    assert str(saved['sample_sha']) == hashlib.sha256(idx.tobytes()).hexdigest()
            for r, a, b in zip(fit, edges[:-1], edges[1:]):
                used[r][idx[(idx >= a) & (idx < b)]-a] = True
        union = sum(int(v.sum()) for v in used.values())
        budgets.append(dict(fold=fold['fold'], final_sample_seconds=60000,
                            proxy_plus_final_unique_label_seconds=union, extra_seconds=union-60000))
    return budgets


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--new', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    tick = time.perf_counter()
    project = args.project.resolve()
    data = project/'beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data'
    cv = json.loads((project/'configs/cv.json').read_text())
    ys = {r: np.load(data/f'target_{r}.npy') for r in range(10)}
    supplied = pd.read_csv(data/'targets_train.csv')
    assert len(supplied) == sum(map(len, ys.values())) == 281520
    for r, y in ys.items():
        f = supplied[supplied.record == r]
        assert np.array_equal(y, f.target)
        assert np.array_equal(f.identifier, r*100000+np.arange(len(y)))
    old = project/'.worktrees/extended-research/artifacts/extended_research'
    inherited = metric_files(old, ys, cv)
    fresh = metric_files(args.new, ys, cv)
    inner = inner_checks(args.new, cv, ys)
    # Preserve the venv interpreter symlink when constructing child argv.
    executable = project/'.venv/bin/python'
    child = json.loads(subprocess.check_output([str(executable.absolute()), '-c',
        'import sys,numpy,json; print(json.dumps(dict(executable=sys.executable,prefix=sys.prefix,base=sys.base_prefix,numpy=numpy.__version__)))'], text=True))
    assert Path(child['executable']) == executable.absolute()
    assert child['prefix'] != child['base']
    source = Path(__file__).with_name('extended_supervisor.py').read_text()
    assert 'str(args.python.absolute())' in source and 'args.python.resolve()' not in source
    inputs = {}
    for r in range(10):
        for path in [old/'cache'/f'spectral_stage_{r}.npy',
                     project/'.worktrees/spectral-contrasts/reports/spectral_contrasts/cache'/f'contrast_features_night{r}.npy']:
            inputs[str(path.relative_to(project))] = sha(path)
    initial = args.out.with_name('initial_inputs.json')
    if initial.exists():
        assert inputs == json.loads(initial.read_text())['feature_sha256'], 'Recovery inputs changed during training'
    status = json.loads((old/'supervisor_status.json').read_text())
    report = dict(completed_at=datetime.now(timezone.utc).isoformat(),
                  recovery_status='complete' if inner['cells'] == 96 and len(fresh) >= 14 else 'partial',
                  protocol_sha256=sha(project/'configs/cv.json'),
                  source_sha256=sha(Path(__file__)), versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__),
                  inherited=inherited, fresh=fresh, inner=inner, child_environment=child,
                  inherited_weighting_label_budget=label_budget(cv, ys, old/'search_proxies'),
                  feature_sha256=inputs, inherited_failed_rotation_jobs=sum(v=='exit_1' for v in status['results'].values()),
                  limitations=['Inherited inner per-second scores unavailable; hashes validate reported sampling, not historical fitting execution.',
                               'Inherited plan was uncommitted; its original pre-fit registration timing is unverified. Recovery plan was committed before new fits.',
                               'Current feature hashes establish recovery inputs, not pre-run cache immutability.',
                               'Historical fits lack complete package snapshots; current environment is recorded, historical equality not proved.',
                               'Inherited metrics checked, but all architectures and external annotation semantics not certified.',
                               'Outer nights reused; no independent generalization estimate.'],
                  runtime_s=time.perf_counter()-tick)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(inherited=len(inherited), fresh=len(fresh), inner=inner['cells'],
                          runtime_s=report['runtime_s'])), flush=True)


if __name__ == '__main__':
    main()
