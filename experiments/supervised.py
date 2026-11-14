"""Bounded supervised experiments with shared night-separated cross-validation."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'
from pathlib import Path
import sys
import json
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from beacon.evaluation import ROOT, DATA, load_base, run_experiment

OUT = ROOT / 'reports' / 'supervised'
CACHE = OUT / 'cache'
CACHE.mkdir(parents=True, exist_ok=True)
BANDS = [(0.5,4), (4,8), (8,12), (12,16), (16,30), (30,45)]
FEATURE_DESCRIPTION = {
    'amplitude': ['log1p_std', 'log1p_rms', 'log1p_peak_to_peak', 'log1p_mean_absolute_first_difference'],
    'frequency': {'relative_power_bands_hz': BANDS, 'transform': 'log10(relative_power + 1e-6)',
                  'window': '250 samples (1 second), channelwise demean, Hann taper, FFT'},
    'stage': 'one-hot expert hypnogram stages -1,0,1,2,3,4; repeated across each 30-second epoch',
    'context': 'past 30-second mean and current-minus-past for every channel measurement; first observed second padded before recording start; no labels used',
    'sampling_hz': 250,
}


def enriched(record, context=False):
    path = CACHE / f'enriched_v1_{record}_{int(context)}.npy'
    if path.exists():
        return np.load(path)
    if context:
        base = enriched(record, False)
        current = base[:, :120]
        padded = np.concatenate([np.repeat(current[:1],30,axis=0), current])
        csum = np.concatenate([np.zeros((1,current.shape[1])), np.cumsum(padded,axis=0,dtype=np.float64)])
        past = ((csum[30:-1]-csum[:-31])/30).astype(np.float32)
        assert past.shape == current.shape
        result = np.column_stack([base, past, current-past]).astype(np.float32)
        assert np.isfinite(result).all()
        np.save(path,result)
        return result
    signal = np.load(DATA / f'signal_{record}.npy', mmap_mode='r')
    n_seconds = signal.shape[1] // 250
    taper = np.hanning(250).astype(np.float32)
    freqs = rfftfreq(250, 1/250)
    rows = []
    for ch in signal:
        windows = ch[:n_seconds*250].reshape(n_seconds,250)
        centered = windows - windows.mean(axis=1, keepdims=True)
        power = np.abs(rfft(centered * taper, axis=1, workers=1)) ** 2
        total = power[:, (freqs >= 0.5) & (freqs < 45)].sum(axis=1) + 1e-12
        rows.extend([
            np.log1p(windows.std(axis=1)),
            np.log1p(np.sqrt(np.square(windows).mean(axis=1))),
            np.log1p(np.ptp(windows, axis=1)),
            np.log1p(np.abs(np.diff(windows, axis=1)).mean(axis=1)),
        ])
        rows.extend([np.log10(power[:, (freqs>=lo)&(freqs<hi)].sum(axis=1) / total + 1e-6)
                     for lo,hi in BANDS])
    current = np.column_stack(rows).astype(np.float32)
    hypno = pd.read_csv(DATA / 'hypnograms.csv')
    night = hypno[hypno.record == record].sort_values('start_s')
    starts = night.start_s.to_numpy()
    idx = np.maximum(np.searchsorted(starts, np.arange(n_seconds), side='right')-1, 0)
    stages = night.stage.to_numpy()[idx]
    stage_columns = np.column_stack([stages==stage for stage in [-1,0,1,2,3,4]]).astype(np.float32)
    arrays = [current, stage_columns]
    result = np.column_stack(arrays).astype(np.float32)
    assert result.shape[0] == n_seconds and np.isfinite(result).all()
    np.save(path,result)
    print(f'Enriched features record {record}, context={context}: {result.shape}',flush=True)
    return result


def rf(seed):
    return RandomForestClassifier(n_estimators=100, max_depth=16, min_samples_leaf=10,
        max_features='sqrt', class_weight='balanced_subsample', n_jobs=2, random_state=seed)


def hgb(seed):
    return HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=15, learning_rate=.1,
        l2_regularization=1., min_samples_leaf=30, early_stopping=False,
        class_weight='balanced', random_state=seed)


def main():
    specs = [
        ('rf72', load_base, rf, {'features':'original 72 unscaled amplitude and frequency features', 'estimator':rf(42).get_params()}),
        ('hgb72', load_base, hgb, {'features':'original 72 unscaled amplitude and frequency features', 'estimator':hgb(42).get_params()}),
        ('hgb_enriched_stage', lambda r: enriched(r,False), hgb, {'features':FEATURE_DESCRIPTION, 'context_enabled':False, 'estimator':hgb(42).get_params()}),
        ('hgb_enriched_stage_context', lambda r: enriched(r,True), hgb, {'features':FEATURE_DESCRIPTION, 'context_enabled':True, 'estimator':hgb(42).get_params()}),
    ]
    selection = set(sys.argv[1:])
    for name, fn, builder, params in specs:
        if selection and name not in selection:
            continue
        print(f'Running {name}',flush=True)
        run_experiment(name, fn, builder, params, OUT)

if __name__=='__main__':
    main()
