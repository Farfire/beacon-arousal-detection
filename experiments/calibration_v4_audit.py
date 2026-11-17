"""Recompute saved decisions and all metrics, and verify calibration-only cutoffs."""
from calibration_v4 import OUT, CONFIG, f1_curve, metrics, np, pd, json, hashlib, Path


def check_metrics(saved, frame):
    actual = metrics(frame.target.to_numpy(), frame.prediction.to_numpy(), frame.score.to_numpy() if 'score' in frame else None)
    for key, value in actual.items():
        assert np.isclose(saved[key], value), (key, saved[key], value)


def main():
    # Unequal prevalence, tied scores and a no-positive night exercise all objectives.
    ys = [np.array([1, 0, 0, 0]), np.array([1, 1, 0]), np.zeros(3)]
    ss = [np.array([.6, .6, .2, .1]), np.array([.2, .8, .8]), np.array([.2, .5, .5])]
    grid = np.unique(np.quantile(np.concatenate(ss), np.linspace(0, 1, 201)))
    for y, s in zip(ys, ss):
        assert np.allclose(f1_curve(y, s, grid), [metrics(y, (s >= t).astype(np.int8))['f1'] for t in grid])
    assert np.argmax(np.array([.3, .5, .5])) == 1
    files = sorted(OUT.glob('v4_*.json'))
    assert len(files) == 18
    checks = []
    for path in files:
        result = json.loads(path.read_text())
        assert result['status'] == 'complete' and not result['warnings']
        assert result['protocol'] == CONFIG
        assert result['protocol_sha256'] == hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()
        for rel, digest in result['source_hashes'].items():
            assert hashlib.sha256((OUT.parents[1] / rel).read_bytes()).hexdigest() == digest
        frame = pd.read_csv(OUT / f'{result["name"]}_predictions.csv')
        assert len(frame) == 281520 and not frame.duplicated(['record', 'second']).any()
        assert set(frame.prediction.unique()) <= {0, 1}
        for record, group in frame.groupby('record'):
            truth = np.load(OUT.parents[1] / f'beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data/target_{record}.npy')
            assert np.array_equal(group.second, np.arange(len(truth))) and np.array_equal(group.target, truth)
            check_metrics(result['per_night'][str(record)], group)
        check_metrics(result['pooled'], frame)
        for fold in result['folds']:
            expected = CONFIG['folds'][fold['fold']]
            assert all(fold[k] == expected[k] for k in ('fit', 'calibration', 'validation'))
            group = frame[frame.fold == fold['fold']]
            assert set(group.record.unique()) == set(expected['validation'])
            check_metrics(fold, group)
            if 'score' not in frame:
                continue
            assert np.isfinite(group.score).all()
            assert np.array_equal(group.prediction, (group.score >= fold['threshold']).astype(np.int8))
            rel = fold['calibration_reliability']; grid = np.array(rel['grid'])
            curves = []; cal_targets = []; cal_scores = []
            model = result['name'][3:].rsplit('_' + result['params']['method'], 1)[0]
            for night in fold['calibration']:
                with np.load(OUT / f'cache/{model}_fold{fold["fold"]}_night{night}.npz') as data:
                    assert len(data['target']) and np.isfinite(data['score']).all()
                    truth = np.load(OUT.parents[1] / f'beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data/target_{night}.npy')
                    assert np.array_equal(data['target'], truth)
                    cal_targets.append(data['target'].copy()); cal_scores.append(data['score'].copy())
                    curve = f1_curve(data['target'], data['score'], grid); curves.append(curve)
                    assert np.allclose(curve, rel['night_f1_curves'][str(night)])
            assert np.allclose(grid, np.unique(np.quantile(np.concatenate(cal_scores), np.linspace(0, 1, 201))))
            assert np.allclose(f1_curve(np.concatenate(cal_targets), np.concatenate(cal_scores), grid), rel['pooled_f1_curve'])
            method = result['params']['method']
            objective = curves[0] if method == 'single_common_grid' else np.array(rel['pooled_f1_curve']) if method == 'pooled_two' else np.min(curves, axis=0)
            assert fold['threshold'] == grid[np.argmax(objective)]
        checks.append(dict(name=result['name'], prediction_sha256=hashlib.sha256((OUT/f'{result["name"]}_predictions.csv').read_bytes()).hexdigest(), rows=len(frame)))
    (OUT/'audit.json').write_text(json.dumps(dict(status='passed', result_count=len(checks), checks=checks, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=2)+'\n')
    print('Audit passed:', len(checks), 'results')

if __name__ == '__main__':
    main()
