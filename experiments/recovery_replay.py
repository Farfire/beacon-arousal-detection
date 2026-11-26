"""Replay frozen source banks and audit calibration of all inherited decoders."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import json
import time

import numpy as np
import pandas as pd
from scipy.special import logit
import torch

from extended_replay import references
from extended_decoding import POLICIES, load, decode
from recovery_audit import counts, scores, sha


def hysteresis(s, cut, gap):
    out = np.zeros(len(s), bool)
    start = 0
    while start < len(s):
        if s[start] < cut-gap:
            start += 1
            continue
        end = start+1
        while end < len(s) and s[end] >= cut-gap:
            end += 1
        if np.any(s[start:end] >= cut):
            out[start:end] = True
        start = end
    return out


def brute_check(fn):
    rng = np.random.default_rng(20261127)
    for n in range(1, 11):
        for lo, hi, cost in ((2, 4, .6), (3, 6, 2.)):
            x = np.ascontiguousarray(rng.normal(size=n))
            pred = decode(x, .2, (lo, hi, cost), fn)
            objective = lambda mask: float((x[mask]-.2).sum()-cost*np.count_nonzero(np.diff(np.r_[False, mask, False].astype(int)) == 1))
            best = 0.
            for i in range(2**n):
                mask = (i & (1 << np.arange(n))) != 0
                edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
                durations = edges[1::2]-edges[::2]
                if np.all((durations >= lo) & (durations <= hi)):
                    best = max(best, objective(mask))
            assert abs(objective(pred)-best) < 1e-10


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = args.project.resolve()
    old = root/'.worktrees/extended-research/artifacts/extended_research'
    cv = json.loads((root/'configs/cv.json').read_text())
    data = root/'beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data'
    ys = {r: np.load(data/f'target_{r}.npy') for r in range(10)}
    cfg = SimpleNamespace(data=data, psd=root/'.worktrees/arousal-morphology/artifacts/arousal_morphology',
        contrast=root/'.worktrees/spectral-contrasts/reports/spectral_contrasts/cache',
        queue=root/'.worktrees/temporal-queue/artifacts/temporal_queue',
        channel=root/'.worktrees/channel-montage/artifacts/channel_montage')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    started = time.perf_counter()
    banks = references(cfg, ys)
    fn, source_hash = load(args.out)
    brute_check(fn)
    result = []
    for bankname, bank in banks.items():
        for name, params in POLICIES:
            path = old/f'decode_{bankname}_{name}.json'
            summary = json.loads(path.read_text())
            prediction = pd.read_csv(old/f'decode_{bankname}_{name}_predictions.csv')
            cuts = []
            for f in cv['folds']:
                k, c = f['fold'], f['calibration'][0]
                proba = bank[k][c]
                cs = np.ascontiguousarray(logit(np.clip(proba, 1e-6, 1-1e-6)))
                grid = np.unique(np.quantile(proba, np.linspace(0, 1, 201)))
                values = []
                for t in grid:
                    tc = float(logit(np.clip(t, 1e-6, 1-1e-6)))
                    pred = decode(cs, tc, params, fn)
                    values.append(scores(counts(ys[c], pred))['f1'])
                threshold = float(grid[np.argmax(values)])
                reported = summary['params']['rules'][k]
                assert abs(reported['emission_threshold']-threshold) < 1e-12
                assert abs(reported['calibration_f1']-max(values)) < 1e-12
                cuts.append(threshold)
                tc = float(logit(np.clip(threshold, 1e-6, 1-1e-6)))
                for r in f['validation']:
                    s = np.ascontiguousarray(logit(np.clip(bank[k][r], 1e-6, 1-1e-6)))
                    pred = decode(s, tc, params, fn)
                    if isinstance(params, float):
                        assert np.array_equal(pred, hysteresis(s, tc, params))
                    saved = prediction[prediction.record == r].sort_values('second').prediction
                    assert np.array_equal(pred, saved), (bankname, name, k, r)
            result.append(dict(name=path.stem, calibration_cutoffs=cuts, pooled=summary['pooled'],
                               folds=summary['folds'], per_night=summary['per_night']))
            print(path.stem, 'replayed', flush=True)
    report = dict(decoder_source_sha256=source_hash, decoders=result,
                  exhaustive_small_interval_objectives=20, independent_hysteresis_nights=60,
                  runtime_s=time.perf_counter()-started,
                  limitations='Replays fixed policies; selecting the highest validation result remains exploratory.')
    (args.out/'decoder_replay.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
