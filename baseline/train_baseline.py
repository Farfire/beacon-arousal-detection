"""Small reproducible Random Forest baseline; raw competition files stay untouched."""
from pathlib import Path
import json
import hashlib
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data'
OUT = ROOT / 'baseline' / 'artifacts'
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42


def features(record):
    """Six amplitude/frequency features per channel, one row per second."""
    cached = OUT / f'features_{record}.npy'
    if cached.exists():
        return np.load(cached)
    signal = np.load(DATA / f'signal_{record}.npy', mmap_mode='r')
    assert signal.ndim == 2 and signal.shape[1] % 250 == 0
    freq = np.fft.rfftfreq(250, 1 / 250)
    keep = (freq >= 1) & (freq <= 40)
    rows = []
    for channel in signal:
        windows = channel.reshape(-1, 250)
        assert np.isfinite(windows).all()
        power = np.abs(np.fft.rfft(windows, axis=-1)[:, keep]) ** 2
        total = power.sum(axis=1)
        mean = np.divide((power * freq[keep]).sum(axis=1), total,
                         out=np.zeros_like(total), where=total > 0)
        rows.extend([windows.std(axis=1), windows.min(axis=1), windows.max(axis=1),
                     np.ptp(windows, axis=1), freq[keep][power.argmax(axis=1)], mean])
    result = np.column_stack(rows).astype(np.float32)
    assert np.isfinite(result).all()
    np.save(cached, result)
    print(f'Extracted record {record}: {result.shape}', flush=True)
    return result


def model():
    return RandomForestClassifier(n_estimators=100, max_depth=16, min_samples_leaf=10,
                                  max_features='sqrt', class_weight='balanced_subsample',
                                  n_jobs=4, random_state=SEED)


def main():
    started = time.time()
    recordings = pd.read_csv(DATA / 'recordings.csv')
    train_ids = recordings.loc[recordings.split == 'train', 'record'].tolist()
    test_ids = recordings.loc[recordings.split == 'test', 'record'].tolist()
    xs = {r: features(r) for r in train_ids + test_ids}
    ys = {r: np.load(DATA / f'target_{r}.npy').astype(np.int8) for r in train_ids}
    for r in train_ids:
        assert len(xs[r]) == len(ys[r]) and set(np.unique(ys[r])) <= {0, 1}
    validation = [8, 9]
    fit_ids = [r for r in train_ids if r not in validation]
    xfit = np.concatenate([xs[r] for r in fit_ids])
    yfit = np.concatenate([ys[r] for r in fit_ids])
    xval = np.concatenate([xs[r] for r in validation])
    yval = np.concatenate([ys[r] for r in validation])
    print('Training validation model on nights 0–7; holding out 8–9', flush=True)
    fitted = model().fit(xfit, yfit)
    prob = fitted.predict_proba(xval)[:, 1]
    thresholds = np.arange(.05, .81, .025)
    scores = [f1_score(yval, prob >= t) for t in thresholds]
    threshold = float(thresholds[int(np.argmax(scores))])
    pred = prob >= threshold
    rng = np.random.default_rng(SEED)
    summary = {
        'seed': SEED, 'fit_records': fit_ids, 'validation_records': validation,
        'threshold': threshold, 'validation_f1': float(f1_score(yval, pred)),
        'validation_precision': float(precision_score(yval, pred, zero_division=0)),
        'validation_recall': float(recall_score(yval, pred)),
        'random_validation_f1': float(f1_score(yval, rng.random(len(yval)) < yfit.mean())),
        'validation_note': 'Threshold selected on these held-out nights; score is a development estimate, not an unbiased final test.',
        'model_parameters': model().get_params(),
    }
    pd.DataFrame({'record':np.concatenate([np.full(len(ys[r]),r) for r in validation]),
                  'target':yval, 'probability':prob}).to_csv(OUT/'validation_predictions.csv', index=False)
    print(json.dumps(summary, indent=2), flush=True)
    print('Refitting final model on all ten training nights', flush=True)
    final = model().fit(np.concatenate([xs[r] for r in train_ids]),
                        np.concatenate([ys[r] for r in train_ids]))
    joblib.dump({'model': final, 'threshold': threshold}, OUT / 'model.joblib', compress=3)
    predictions = pd.concat([pd.DataFrame({
        'identifier': r * 100000 + np.arange(len(xs[r])),
        'target': (final.predict_proba(xs[r])[:, 1] >= threshold).astype(np.int8)
    }) for r in test_ids], ignore_index=True)
    sample = pd.read_csv(DATA / 'sample.csv')
    assert sample.identifier.is_unique and predictions.identifier.is_unique
    assert set(sample.identifier) == set(predictions.identifier)
    submission = sample[['identifier']].merge(predictions, on='identifier', validate='one_to_one', sort=False)
    assert submission.identifier.equals(sample.identifier)
    assert not submission.isna().any().any() and set(submission.target.unique()) <= {0, 1}
    path = OUT / 'submission_fabian_rf.csv'
    submission.to_csv(path, index=False)
    summary.update(submission_rows=len(submission), predicted_arousal_seconds=int(submission.target.sum()),
                   submission_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   elapsed_seconds=round(time.time() - started, 1))
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'Saved verified submission: {path}\n{json.dumps(summary, indent=2)}', flush=True)


if __name__ == '__main__':
    main()
