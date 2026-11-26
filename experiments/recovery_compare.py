"""Replay unchanged V1 controls and describe paired night uncertainty."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from recovery_audit import counts, scores, sha


def cut(y, s):
    grid = np.unique(np.quantile(s, np.linspace(0, 1, 201)))
    return float(grid[np.argmax([scores(counts(y, s >= t))['f1'] for t in grid])])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--new', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    root = args.project.resolve()
    cv = json.loads((root/'configs/cv.json').read_text())
    data = root/'beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data'
    ys = {r: np.load(data/f'target_{r}.npy') for r in range(10)}
    source = root/'.worktrees/spectral-windows/reports/spectral_windows'
    controls, statistics = {}, {}
    for name, expected in dict(rf72_control=.18404819968440683, contextual_hgb_control=.5800728872997318,
                              hgb_control=.7432950191570882, catboost_control=.7416580247666688,
                              ensemble_control=.7472876788058876).items():
        metadata = json.loads((source/f'{name}.json').read_text())
        assert metadata['protocol'] == cv
        assert metadata['protocol_file_sha256'] == sha(root/'configs/cv.json')
        per_night, by_fold, cuts = {}, [], []
        for f in cv['folds']:
            c, k = f['calibration'][0], f['fold']
            with np.load(source/'cache'/f'{name}_fold{k}_night{c}.npz') as z:
                assert np.array_equal(z['target'], ys[c])
                threshold = cut(ys[c], z['score'])
            cuts.append(threshold)
            for r in f['validation']:
                with np.load(source/'cache'/f'{name}_fold{k}_night{r}.npz') as z:
                    assert np.array_equal(z['target'], ys[r]) and np.isfinite(z['score']).all()
                    per_night[r] = counts(ys[r], z['score'] >= threshold)
            by_fold.append(scores(sum(per_night[r] for r in f['validation'])))
        matrix = np.stack([per_night[r] for r in range(10)])
        pooled = scores(matrix.sum(0))
        assert abs(pooled['f1']-expected) < 1e-14
        controls[name] = dict(pooled=pooled, folds=by_fold, per_night={str(r):scores(x) for r,x in per_night.items()}, cutoffs=cuts)
        statistics[name] = matrix
    frozen = root/'.worktrees/extended-research/artifacts/extended_research/reference_queue_thirds_predictions.csv'
    candidates = [frozen]+sorted(args.new.glob('nested*_predictions.csv'))
    for path in candidates:
        frame = pd.read_csv(path, float_precision='round_trip').sort_values(['record','second'])
        statistics[path.name.removesuffix('_predictions.csv')] = np.stack([counts(f.target, f.prediction) for _,f in frame.groupby('record')])
    assert abs(scores(statistics['reference_queue_thirds'].sum(0))['f1']-.7840553235908142) < 1e-14
    rng = np.random.default_rng(20261127)
    draws = rng.integers(0, 10, size=(10000, 10))
    report = {}
    for name, matrix in statistics.items():
        if not name.startswith('nested'):
            continue
        comparisons = {}
        for ref in ('hgb_control','ensemble_control','reference_queue_thirds'):
            other = statistics[ref]
            bs, br = matrix[draws].sum(1), other[draws].sum(1)
            delta = 2*bs[:,0]/(2*bs[:,0]+bs[:,1]+bs[:,2])-2*br[:,0]/(2*br[:,0]+br[:,1]+br[:,2])
            changes = [scores(a)['f1']-scores(b)['f1'] for a,b in zip(matrix,other)]
            fold_changes = [scores(matrix[f['validation']].sum(0))['f1']-scores(other[f['validation']].sum(0))['f1'] for f in cv['folds']]
            comparisons[ref] = dict(pooled_delta=scores(matrix.sum(0))['f1']-scores(other.sum(0))['f1'],
                night_delta=changes, fold_delta=fold_changes, improved_nights=sum(v>0 for v in changes),
                bootstrap_95_delta=np.quantile(delta,[.025,.975]).tolist())
        report[name] = dict(pooled=scores(matrix.sum(0)), comparison=comparisons)
    args.out.write_text(json.dumps(dict(controls=controls, candidates=report,
        bootstrap=dict(seed=20261127, draws=10000, unit='entire recording', interpretation='Descriptive uncertainty on reused development nights, no independent-patient or multiplicity-adjusted inference'),
        controls_refitted_this_run=False, controls_prediction_replay=True), indent=2)+'\n')
    print('controls replayed; compared',len(report),'nested outputs',flush=True)


if __name__ == '__main__':
    main()
