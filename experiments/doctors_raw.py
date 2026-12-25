"""100 Hz waveform input for the raw-signal model. Usage: doctors_raw.py RAW_DIR OUT_DIR night...
12 channels band-limited 0.3-45 Hz plus an EMG envelope (10-100 Hz, rectified), scaled per night by a robust SD, int16 (1/1000 SD)."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
from pathlib import Path
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt


def night(x):
    sec = len(x) // 250
    out = np.empty((sec * 100, 13), np.int16)
    for c in range(13):
        v = x[:sec * 250, c if c < 12 else 10].astype(np.float64)
        v = v - np.median(v)
        if c < 12:
            v = sosfiltfilt(butter(2, (.3, 45), 'bandpass', fs=250, output='sos'), v)
        else:
            v = np.log(np.abs(sosfiltfilt(butter(4, (10, 100), 'bandpass', fs=250, output='sos'), v)) + .1)
        v = resample_poly(v, 2, 5)
        v -= np.median(v)
        a, b = np.percentile(v, (16, 84))
        out[:, c] = np.clip(v / max((b - a) / 2, 1e-3) * 1000, -20000, 20000)
    return out


if __name__ == '__main__':
    raw, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    for r in map(int, sys.argv[3:]):
        s = np.load(raw / f'signal_{r}.npy', mmap_mode='r')
        o = night(np.asarray(s if s.shape[0] > s.shape[1] else s.T))
        np.save(dst / f'raw100_{r}.npy', o)
        print(r, o.shape, o.std(0).round(-1).tolist(), flush=True)
