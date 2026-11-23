"""Label-free bandwidth compatibility gate; no classifier or cutoff fitting."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'
from pathlib import Path
import hashlib
import json
import platform
import sys
import time
import traceback
import warnings
import numpy as np
import pandas as pd
import scipy
from scipy.signal import welch, get_window
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data'
OUT = ROOT / 'reports/spectral_slope'
SETTINGS = dict(fs=250, window=['tukey', .5], nperseg=1000, noverlap=500,
                nfft=1000, detrend='constant', scaling='density',
                return_onesided=True, axis=-1, average='mean')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def slope(frequency, power):
    keep = (frequency >= 30) & (frequency <= 45)
    x = np.log10(frequency[keep])
    x -= x.mean()
    p = power[..., keep]
    good = np.isfinite(p).all(axis=-1) & (p > 0).all(axis=-1)
    result = np.full(p.shape[:-1], np.nan)
    result[good] = np.log10(p[good]) @ x / (x @ x)
    return result


def self_check():
    f = np.arange(0, 125.25, .25)
    assert ((f >= 30) & (f <= 45)).sum() == 61
    p = np.maximum(f, .25) ** -2.5
    assert np.isclose(slope(f, p), -2.5, atol=1e-12)
    assert np.isclose(slope(f, p * 1e-18), -2.5, atol=1e-12)
    assert np.isnan(slope(f, np.zeros_like(f)))
    bad = p.copy(); bad[f == 35] = 0
    assert np.isnan(slope(f, bad))
    bad[f == 35] = np.inf
    assert np.isnan(slope(f, bad))
    noisy = p * np.exp(np.sin(f))
    keep = (f >= 30) & (f <= 45)
    independent = np.linalg.lstsq(np.column_stack([np.log10(f[keep]), np.ones(61)]), np.log10(noisy[keep]), rcond=None)[0][0]
    assert np.isclose(slope(f, noisy), independent, atol=1e-12)
    settings = {**SETTINGS, 'window': tuple(SETTINGS['window'])}
    hz, psd = welch(np.zeros((2, 7500)), **settings)
    assert psd.shape == (2, 501) and np.isnan(slope(hz, psd)).all()


def verify():
    result = json.loads((OUT/'audit.json').read_text())
    for path, sha in result['source_hashes'].items():
        assert digest(ROOT/path) == sha
    values = []; spectra = []
    window = get_window(('tukey', .5), 1000, fftbins=True)
    for record in range(10):
        path = OUT/'cache'/f'night{record}.npz'
        assert digest(path) == result['cache_hashes'][path.name]
        with np.load(path) as z:
            f, p, starts = z['frequency'], z['power'], z['starts']
        assert starts.tolist() == result['sample_starts_seconds'][str(record)]
        signal = np.load(DATA/f'signal_{record}.npy', mmap_mode='r')
        # Independently average explicit tapered periodograms for one real block/night.
        raw = signal[0, starts[0]*250:(starts[0]+30)*250].astype(np.float64)
        segments = np.lib.stride_tricks.sliding_window_view(raw, 1000)[::500]
        transformed = np.fft.rfft((segments-segments.mean(axis=1, keepdims=True))*window)
        manual = (abs(transformed)**2/(250*(window@window))).mean(axis=0)
        manual[1:-1] *= 2
        assert np.allclose(manual, p[0,0], rtol=1e-11, atol=1e-15)
        keep = (f >= 30) & (f <= 45)
        independent = np.linalg.lstsq(np.column_stack([np.log10(f[keep]), np.ones(61)]), np.log10(p[...,keep]).reshape(-1,61).T, rcond=None)[0][0]
        assert np.allclose(independent.reshape(32,12), slope(f,p), rtol=1e-12, atol=1e-12)
        low = np.median(p[..., (f>=25)&(f<30)], axis=-1)
        values.append(np.median(p[..., (f>=35)&(f<45)],axis=-1)/low)
        spectra.append(p[:,:8]/low[:,:8,None])
    values = np.stack(values)[:,:,:8]
    assert float((values<.01).mean()) == result['gate']['observed_fraction']
    assert float(np.median(values)) == result['measured']['median_eeg_high_low_ratio']
    assert np.allclose(np.median(np.stack(spectra),axis=(0,1,2)),result['aggregate_spectrum']['median_eeg_relative_psd'],rtol=0,atol=0)
    output = dict(status='passed', audit_sha256=digest(OUT/'audit.json'), explicit_periodogram_blocks=10, independent_lstsq_slopes=3840, cached_nights=10, labels_read=False, trained_models=0)
    (OUT/'verification.json').write_text(json.dumps(output,indent=2)+'\n')
    print('INDEPENDENT VERIFICATION PASSED')


def main():
    self_check()
    started = time.time()
    cache = OUT / 'cache'; cache.mkdir(parents=True, exist_ok=True)
    channels = pd.read_csv(DATA / 'channels.csv').sort_values('index')
    records = pd.read_csv(DATA / 'recordings.csv')
    assert channels['index'].tolist() == list(range(12))
    assert channels.type.tolist() == ['eeg'] * 8 + ['eog', 'eog', 'emg', 'ecg']
    assert records[records.split == 'train'].record.tolist() == list(range(10))
    spectra = []; slopes = []; ratios = []; starts_by_record = {}; inputs = []; caught_warnings = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for record in range(10):
            tick = time.time()
            path = DATA / f'signal_{record}.npy'
            signal = np.load(path, mmap_mode='r')
            row = records[records.record == record].iloc[0]
            assert signal.shape == (12, int(row.n_samples)) and row.sample_rate == 250
            assert signal.dtype == np.float32 and signal.shape[1] % 250 == 0
            n = signal.shape[1] // 250
            starts = np.linspace(0, n - 30, 32, dtype=int)
            assert np.all(np.diff(starts) >= 30)
            starts_by_record[str(record)] = starts.tolist()
            blocks = np.stack([signal[:, s*250:(s+30)*250] for s in starts]).astype(np.float64)
            assert np.isfinite(blocks).all()
            f, p = welch(blocks, **{**SETTINGS, 'window': tuple(SETTINGS['window'])})
            assert p.shape == (32, 12, 501) and np.isfinite(p).all()
            assert np.all(np.any(p > 0, axis=(0, 2))), 'Wholly zero channel'
            low = np.median(p[..., (f >= 25) & (f < 30)], axis=-1)
            high = np.median(p[..., (f >= 35) & (f < 45)], axis=-1)
            ratio = np.divide(high, low, out=np.full_like(high, np.nan), where=low > 0)
            assert np.isfinite(ratio).all(), 'Undefined attenuation ratio'
            spectra.append(p); slopes.append(slope(f, p)); ratios.append(ratio)
            np.savez_compressed(cache / f'night{record}.npz', frequency=f, power=p, starts=starts)
            inputs.append(dict(record=record, shape=list(signal.shape), sampled_block_sha256=hashlib.sha256(blocks.tobytes()).hexdigest(), elapsed_seconds=time.time()-tick))
            print('SCANNED', record, 'median EEG ratio', np.median(ratio[:, :8]), flush=True)
        caught_warnings = [dict(category=w.category.__name__, message=str(w.message)) for w in caught]
    spectra = np.stack(spectra); slopes = np.stack(slopes); ratios = np.stack(ratios)
    fraction = float((ratios[:, :, :8] < .01).mean())
    per_night = []
    for r in range(10):
        per_channel = []
        for c, name in enumerate(channels.name):
            good = np.isfinite(slopes[r, :, c]) & np.isfinite(slopes[r, :, 10])
            rho = None
            if good.sum() >= 3 and np.ptp(slopes[r, good, c]) > 0 and np.ptp(slopes[r, good, 10]) > 0:
                rho = float(spearmanr(slopes[r, good, c], slopes[r, good, 10]).statistic)
            per_channel.append(dict(channel=name, median_high_low_ratio=float(np.median(ratios[r, :, c])), fraction_below_001=float((ratios[r, :, c] < .01).mean()), valid_slopes=int(good.sum()), median_slope=float(np.nanmedian(slopes[r, :, c])) if good.any() else None, emg_slope_rank_correlation=rho))
        per_night.append(dict(record=r, channels=per_channel))
    normalized = spectra[:, :, :8] / np.median(spectra[:, :, :8, (f >= 25) & (f < 30)], axis=-1)[..., None]
    # Aggregate spectra only; individual spectra remain in ignored cache.
    median_spectrum = np.median(normalized, axis=(0, 1, 2))
    result = dict(status='complete', decision='stop_modeling_bandwidth_gate' if fraction >= .9 else 'needs_separate_modeling_plan',
                  gate=dict(ratio_limit=.01, fraction_limit=.9, observed_fraction=fraction, passed=fraction < .9),
                  measured=dict(median_eeg_high_low_ratio=float(np.median(ratios[:, :, :8])), sampled_seconds=9600, eeg_block_channel_pairs=2560, valid_eeg_slopes=int(np.isfinite(slopes[:, :, :8]).sum())),
                  settings=dict(welch=SETTINGS, block_seconds=30, blocks_per_record=32, records=list(range(10)), slope_band_hz=[30,45], slope_points=61, slope_estimator='ordinary least squares log10 PSD vs log10 frequency; no residual trimming; diagnostic only', attenuation='median PSD[35,45)/median PSD[25,30)', threads=2, seed=None),
                  sample_starts_seconds=starts_by_record, inputs=inputs, per_night=per_night,
                  aggregate_spectrum=dict(frequency_hz=f.tolist(), median_eeg_relative_psd=median_spectrum.tolist()),
                  versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__),
                  source_hashes={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__), OUT/'PLAN.md', ROOT/'configs/cv.json']},
                  metadata_hashes={p.name:digest(p) for p in [DATA/'channels.csv', DATA/'recordings.csv', DATA/'arousals-walkthrough-notebook.ipynb']},
                  cache_hashes={p.name:digest(p) for p in sorted(cache.glob('night*.npz'))},
                  warnings=caught_warnings, elapsed_seconds=time.time()-started, trained_models=0, submissions=0,
                  limits=['Label-free sampled training blocks only, no target/stage labels or test recordings read.', 'Acquisition filter response unknown: attenuation is measured; hardware cutoff and neural origin are not established.', 'Initial exploratory excerpts motivated the gate; full scan is descriptive confirmation, not independent hypothesis testing.', 'No predictive F1 measured; original V1 controls/champions not refitted or modified.'])
    assert not caught_warnings
    (OUT/'audit.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(decision=result['decision'], gate=result['gate'], measured=result['measured']), indent=2), flush=True)


if __name__ == '__main__':
    if '--self-check' in sys.argv:
        self_check(); print('SELF CHECK PASSED')
    elif '--verify' in sys.argv:
        verify()
    else:
        try:
            main()
        except Exception:
            OUT.mkdir(parents=True, exist_ok=True)
            with (OUT/'failures.jsonl').open('a') as handle:
                handle.write(json.dumps(dict(timestamp=time.time(), error=traceback.format_exc()))+'\n')
            raise
