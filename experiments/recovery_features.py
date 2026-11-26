"""Independent NumPy reconstruction of the inherited stage/spectral cache."""
import argparse
import json
import os
from pathlib import Path
import time

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '2'

import numpy as np
import pandas as pd
from extended_grid import extras


def scale(x):
    q = np.quantile(x, [.25, .5, .75], axis=0)
    return np.clip((x-q[1])/np.maximum(q[2]-q[0], .05), -12, 12).astype(np.float32)


def reconstruct(psd, stage):
    bands = np.stack([psd[..., a:b].sum(-1) for a, b in ((1,4),(4,8),(8,12),(12,16),(16,25),(25,35))], -1)
    db = 10*np.log10(np.maximum(bands, 1e-12))
    n = len(db)
    flat = db.reshape(n, -1)
    residual = np.empty_like(flat)
    for s in np.unique(stage):
        sel = stage == s
        residual[sel] = flat[sel]-np.median(flat[sel] if sel.sum() >= 60 else flat, axis=0)
    pieces = [scale(flat), residual, np.tanh(residual/6)]
    for width in (4, 12):
        padded = np.pad(bands, ((width//2, width//2-1), (0,0), (0,0)), mode='edge')
        average = np.lib.stride_tricks.sliding_window_view(padded, width, axis=0).mean(-1, dtype=np.float64).astype(bands.dtype)
        level = 10*np.log10(np.maximum(average, 1e-12))
        pieces += [scale(level.reshape(n, -1)), (db-level).reshape(n, -1)]
    pieces += [scale(db[..., 4:].mean(2)-db[..., 0]), scale(db[..., 1]-db[..., 2])]
    starts = np.r_[0, np.flatnonzero(stage[1:] != stage[:-1])+1]
    ends = np.r_[starts[1:], n]
    age, left = np.empty(n), np.empty(n)
    for a, b in zip(starts, ends):
        age[a:b] = np.arange(b-a)
        left[a:b] = np.arange(b-a)[::-1]
    pieces += [np.log1p(age)[:, None], np.log1p(left)[:, None]]
    return np.column_stack(pieces).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = args.project.resolve()
    hyp = pd.read_csv(root/'beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data/hypnograms.csv')
    started = time.perf_counter()
    results = []
    for r in range(10):
        cache = np.load(root/f'.worktrees/extended-research/artifacts/extended_research/cache/spectral_stage_{r}.npy', mmap_mode='r')
        base = np.load(root/f'.worktrees/spectral-contrasts/reports/spectral_contrasts/cache/contrast_features_night{r}.npy', mmap_mode='r')
        assert cache.shape == (len(base), 1176)
        assert np.array_equal(cache[:, :646], base)
        p = np.load(root/f'.worktrees/arousal-morphology/artifacts/arousal_morphology/psd_{r}.npy', mmap_mode='r')
        h = hyp[hyp.record == r]
        stage = h.stage.to_numpy()[np.searchsorted(h.start_s, np.arange(len(base)), side='right')-1]
        expected = reconstruct(p[..., :36], stage)
        actual = extras(p[..., :36], stage)
        assert np.array_equal(actual, cache[:, 646:]), 'Cache differs from inherited feature code'
        error = float(np.max(abs(expected-cache[:, 646:])))
        static = np.r_[0:216, 504:530]
        assert np.allclose(expected[:, static], cache[:, 646+static], rtol=1e-5, atol=5e-5)
        results.append(dict(record=r, seconds=len(base), columns=1176, exact_inherited_code_match=True,
            independent_max_abs_error=error, independent_cells_abs_error_gt_0_001=int(np.sum(abs(expected-cache[:,646:]) > 1e-3))))
    args.out.write_text(json.dumps(dict(nights=results, full_column_source_reconstruction=True,
        independent_smoothing='Diagnostic only: direct sliding sums versus scipy running filter can differ in log-power near zero; no feature change or accuracy claim.',
        method='Exact inherited source replay plus independent NumPy direct-window means and explicit stage runs',
        label_role='No arousal labels read; full-night expert stages and signals only; offline exception',
        runtime_s=time.perf_counter()-started), indent=2)+'\n')
    print('all 10 caches reconstructed', flush=True)


if __name__ == '__main__':
    main()
