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


def nested_audit(out, cv, ys, queue):
    if not (out/'nested_summary.json').exists():
        return dict(status='not_yet_evaluated')
    families = ('hgb', 'cat', 'lgb', 'xgb')
    banks = {name:{} for name in families}
    overall, average, mixed = {}, {}, {}
    for fold in cv['folds']:
        k = fold['fold']
        cells = [json.loads(p.read_text()) for p in (out/'grid'/f'fold{k}').glob('*__*.json')]
        assert len(cells) == 32 and all(x['status'] == 'complete' for x in cells)
        key = lambda d: (-d['inner_mean_ap'], -d['inner_mean_transferred_f1'], '__'.join(d['spec']))
        winners = []
        for family in families:
            best = sorted([d for d in cells if d['spec'][0] == family], key=key)[0]
            meta = json.loads((out/'final'/f'{family}_fold{k}.json').read_text())
            assert meta['selection'] == best and meta['outer'] == fold
            assert meta['fit_sample_seconds'] == 60000 and meta['seed'] == 42+k
            n = sum(len(ys[r]) for r in fold['fit'])
            idx = np.random.default_rng(42+k).choice(n, 60000, replace=False)
            import hashlib
            assert meta['sample_sha'] == hashlib.sha256(idx.tobytes()).hexdigest()
            with np.load(out/'final'/f'{family}_fold{k}.npz') as z:
                assert set(map(int, z.files)) == set(fold['calibration']+fold['validation'])
                banks[family][k] = {int(r):z[r] for r in z.files}
            winners.append(best)
        selected = json.loads((out/'final'/f'selection_fold{k}.json').read_text())
        assert selected['winner'] == sorted(winners, key=key)[0]['spec']
        overall[k] = banks[selected['winner'][0]][k]
        average[k] = {r:np.mean([banks[f][k][r] for f in families], axis=0) for r in overall[k]}
        mixed[k] = {r:.75*queue[k][r]+.25*s for r,s in average[k].items()}
    banks.update(nested_overall=overall, nested_family_average=average, nested_queue_25pct=mixed)
    checked = []
    for name, bank in banks.items():
        for robust in (False, True):
            label = name+('_thirds' if robust else '')
            d = json.loads((out/f'{label}.json').read_text())
            frame = pd.read_csv(out/f'{label}_predictions.csv', float_precision='round_trip')
            for f in cv['folds']:
                k, c = f['fold'], f['calibration'][0]
                s, y = bank[k][c], ys[c]
                grid = np.unique(np.quantile(s, np.linspace(0,1,201)))
                thirds = np.array_split(np.arange(len(y)),3)
                objectives = []
                for t in grid:
                    full = scores(counts(y, s >= t))['f1']
                    part = np.mean([scores(counts(y[i], s[i] >= t))['f1'] for i in thirds])
                    objectives.append(.5*(full+part) if robust else full)
                threshold = float(grid[np.argmax(objectives)])
                saved_fold = next(z for z in d['folds'] if z['fold'] == k)
                if robust:
                    assert abs(d['params']['thresholds'][str(k)]-threshold) < 1e-12
                else:
                    assert saved_fold['cutoff'] == threshold
                assert abs(saved_fold['calibration']['f1']-scores(counts(y,s>=threshold))['f1']) < 1e-12
                for r in f['validation']:
                    saved = frame[frame.record == r].sort_values('second')
                    expected = bank[k][r]-threshold if robust else bank[k][r]
                    assert np.array_equal(saved.score, expected), (label,k,r)
                    assert np.array_equal(saved.prediction, bank[k][r]>=threshold)
            checked.append(label)
    return dict(status='passed', outputs=checked, selected_on_inner_only=True,
                final_fit_models=12, final_sample_seconds_per_fit=60000)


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
                  nested=nested_audit(args.out, cv, ys, banks['queue']),
                  exhaustive_small_interval_objectives=20, independent_hysteresis_nights=60,
                  runtime_s=time.perf_counter()-started,
                  limitations='Replays fixed policies; selecting the highest validation result remains exploratory.')
    (args.out/'decoder_replay.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
