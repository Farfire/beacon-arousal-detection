"""4 Hz per-channel log-band features, rank-Gauss per night, int8 (Approach 41). Usage: doctors_features.py RAW_DIR OUT_DIR night..."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
from pathlib import Path
import numpy as np
from scipy.fft import rfft
from scipy.special import ndtri

EDGES = (.5, 2, 4, 6, 8, 10, 12, 14, 16, 20, 25, 35, 45, 70, 100)
FS, HOP, WIN = 250, 62.5, 250


def night(x):
    """x: samples x 12 channels at 250 Hz -> (4*seconds, 12*16) float32."""
    sec = len(x) // FS
    pad = np.pad(x[:sec * FS].astype(np.float32), ((WIN, WIN), (0, 0)), mode='reflect')
    centre = np.round((np.arange(4 * sec) + .5) * HOP).astype(int) + WIN
    f = np.fft.rfftfreq(WIN, 1 / FS)
    masks = [(f >= a) & (f < b) for a, b in zip(EDGES[:-1], EDGES[1:])]
    hann = np.hanning(WIN + 1)[:-1].astype(np.float32)
    out = np.empty((4 * sec, x.shape[1], 16), np.float32)
    for i in range(0, 4 * sec, 4096):
        c = centre[i:i + 4096, None]
        w = pad[c + np.arange(-WIN // 2, WIN // 2)].transpose(0, 2, 1)
        q = w[:, :, 94:157]
        w = (w - w.mean(-1, keepdims=True)) * hann
        p = np.abs(rfft(w, axis=-1)) ** 2
        for j, m in enumerate(masks):
            out[i:i + 4096, :, j] = np.log(p[:, :, m].mean(-1) + 1e-6)
        out[i:i + 4096, :, 14] = np.log(np.abs(np.diff(q, axis=-1)).mean(-1) + 1e-6)
        out[i:i + 4096, :, 15] = np.log(np.ptp(q, axis=-1) + 1e-6)
    return out.reshape(4 * sec, -1)


def rank_int8(x):
    r = x.argsort(0, kind='stable').argsort(0, kind='stable')
    return np.clip(np.round(ndtri((r + .5) / len(x)) * 32), -127, 127).astype(np.int8)


if __name__ == '__main__':
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for r in map(int, sys.argv[3:]):
        s = np.load(raw / f'signal_{r}.npy', mmap_mode='r')
        s = s if s.shape[0] > s.shape[1] else s.T
        f = night(np.asarray(s))
        assert np.isfinite(f).all() and f.shape[1] == 192
        np.save(out / f'sub4_{r}.npy', rank_int8(f))
        print(r, s.shape, f.shape, flush=True)
