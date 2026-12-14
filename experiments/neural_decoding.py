"""Structured temporal decoding and AASM-constrained postprocessing on frozen Candidate C neural scores (Approach 33).

Usage:
  .venv/bin/python experiments/neural_decoding.py
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '2'

import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT.parent.parent if ROOT.parent.name == '.worktrees' else ROOT
RAW = MAIN / 'beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data'
DATA = MAIN / 'reports/supervised/cache'
NEURAL_CACHE = MAIN / '.worktrees/fullnight-neural/reports/fullnight_neural/cache/followup/neural'
FINAL_CFGS = json.loads((MAIN / 'reports/fullnight_neural/final_configs.json').read_text())['chosen']
OUT_REPORT = ROOT / 'reports/neural_decoding'
OUT_ART = ROOT / 'artifacts/neural_decoding'
NIGHTS = tuple(range(10))
ALPHAS = (1.00, 0.85, 0.75, 0.65)
STAGES = ('-1', '0', '1', '2', '3', '4')


def load_protocol(name):
    path = ROOT / 'configs' / ('cv.json' if name == 'v1' else 'lono_v1.json')
    return json.loads(path.read_text()), hashlib.sha256(path.read_bytes()).hexdigest()


def load_y(r):
    p = DATA / f'target_{r}.npy'
    return np.load(p if p.exists() else RAW / f'target_{r}.npy').astype(np.int8)


def load_stages(r):
    for p in (DATA / f'enriched_v1_{r}.npy', DATA / f'enriched_v1_{r}_0.npy'):
        if p.exists():
            x = np.load(p)
            assert x.shape[1] == 126 and np.isfinite(x).all()
            return x[:, 120:].argmax(1).astype(np.int8)
    raise FileNotFoundError(r)


def calibrate_pointwise(y, score):
    """Shared 201-quantile grid, >= rule, first-max tie-break."""
    cands = np.unique(np.quantile(score, np.linspace(0.0, 1.0, 201)))
    order = np.argsort(score, kind='stable')
    s = score[order]
    cpos = np.concatenate([[0], np.cumsum(y[order])])
    first = np.searchsorted(s, cands, side='left')
    pp = len(s) - first
    tp = cpos[-1] - cpos[first]
    denom = pp + cpos[-1]
    f = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1), 0.0)
    idx = int(np.argmax(f))
    return float(cands[idx]), float(f[idx])


def runs(b):
    d = np.diff(np.concatenate([[0], b.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def smooth3(s):
    pad = np.concatenate([s[:1], s, s[-1:]])
    return ((pad[:-2] + pad[1:-1] + pad[2:]) / 3.0).astype(np.float64)


def decode_aasm_morph(s, thr, min_dur=3):
    b = (s >= thr).astype(np.int8)
    if len(b) >= 3:
        # Close 1-second gaps (0 surrounded by 1s on both sides).
        gap1 = (b[:-2] == 1) & (b[1:-1] == 0) & (b[2:] == 1)
        b[1:-1][gap1] = 1
    out = np.zeros_like(b)
    for a, e in runs(b):
        if e - a >= min_dur:
            out[a:e] = 1
    return out


def decode_hysteresis(s, t_high, alpha, min_dur=3):
    t_low = alpha * t_high
    low_mask = s >= t_low
    out = np.zeros(len(s), dtype=np.int8)
    for a, e in runs(low_mask):
        if (e - a) >= min_dur and np.any(s[a:e] >= t_high):
            out[a:e] = 1
    return out


def metrics(y, pred, score=None):
    out = dict(
        f1=float(f1_score(y, pred, zero_division=0)),
        precision=float(precision_score(y, pred, zero_division=0)),
        recall=float(recall_score(y, pred, zero_division=0)),
        seconds=int(len(y)),
        positive_seconds=int(y.sum()),
        predicted_positive_seconds=int(pred.sum()),
    )
    if score is not None:
        out['average_precision'] = float(average_precision_score(y, score))
    return out


def event_diagnostics(df, stages):
    ev, fa, overlap_fp_sec = [], [], 0
    for r, g in df.groupby('record'):
        y = g['target'].values
        p = g['prediction'].values
        st = stages[int(r)]
        for a, b in runs(y):
            ev.append(dict(record=int(r), dur=int(b - a), hit=bool(p[a:b].any()), cover=float(p[a:b].mean())))
        for a, b in runs(p):
            if not y[a:b].any():
                fa.append(dict(record=int(r), dur=int(b - a), stage=STAGES[int(st[a])]))
            else:
                overlap_fp_sec += int((y[a:b] == 0).sum())
    ev_df = pd.DataFrame(ev)
    fa_df = pd.DataFrame(fa)
    short = ev_df[ev_df['dur'] <= 5]
    long_ev = ev_df[ev_df['dur'] > 5]
    return dict(
        events=int(len(ev_df)),
        detected=int(ev_df['hit'].sum()),
        event_recall=float(ev_df['hit'].mean()),
        mean_second_coverage=float(ev_df['cover'].mean()),
        short_missed=f"{int((~short['hit']).sum())}/{len(short)}",
        long_missed=f"{int((~long_ev['hit']).sum())}/{len(long_ev)}",
        false_alarm_runs=int(len(fa_df)),
        false_alarm_seconds=int(fa_df['dur'].sum()) if len(fa_df) else 0,
        false_alarm_wake_runs=int((fa_df['stage'] == '0').sum()) if len(fa_df) else 0,
        overlap_overpredicted_seconds=int(overlap_fp_sec),
    )


def load_candidate_c_parts(proto, fold, Y):
    """Exact frozen Candidate C per-family 5-seed probabilities with calibration-only epoch selection."""
    parts, chosen_epochs = {}, {}
    fold_dir = NEURAL_CACHE / f"{proto}_fold{fold['fold']}"
    for fam, cfg in FINAL_CFGS.items():
        arrs = [np.load(fold_dir / f'{cfg}_s{s}.npz') for s in range(5)]
        bank = {}
        for k in arrs[0].files:
            e, r = map(int, k[1:].split('_'))
            bank.setdefault(e, {})[r] = np.mean([a[k] for a in arrs], axis=0).astype(np.float64)
        best_e, best_cf = None, -1.0
        for e in sorted(bank):
            cy = np.concatenate([Y[r] for r in fold['calibration']])
            cs = np.concatenate([bank[e][r] for r in fold['calibration']])
            _, cf = calibrate_pointwise(cy, cs)
            if cf > best_cf:
                best_cf, best_e = cf, e
        parts[fam] = bank[best_e]
        chosen_epochs[fam] = int(best_e)
    return parts, chosen_epochs


def score_dict_prob_mean(parts):
    fams = list(parts)
    return {r: sum(parts[m][r] for m in fams) / len(fams) for r in parts[fams[0]]}


def score_dict_logit_mean(parts):
    fams = list(parts)
    out = {}
    for r in parts[fams[0]]:
        ls = []
        for m in fams:
            p = np.clip(parts[m][r], 1e-6, 1.0 - 1e-6)
            ls.append(np.log(p / (1.0 - p)))
        mean_l = sum(ls) / len(ls)
        out[r] = 1.0 / (1.0 + np.exp(-mean_l))
    return out


def apply_wake_mask(scores, stages):
    return {r: np.where(stages[r] == 1, 0.0, s) for r, s in scores.items()}


def apply_smooth3(scores):
    return {r: smooth3(s) for r, s in scores.items()}


def calibrate_decoder(fold, scores, Y, mode):
    """Select decoder parameters strictly on calibration nights."""
    cal_nights = fold['calibration']
    cy = np.concatenate([Y[r] for r in cal_nights])
    cs = np.concatenate([scores[r] for r in cal_nights])
    if mode == 'pointwise':
        thr, cf = calibrate_pointwise(cy, cs)
        return dict(mode='pointwise', threshold=thr, cal_f1=cf)
    cands = np.unique(np.quantile(cs, np.linspace(0.0, 1.0, 201)))
    if mode == 'aasm_morph':
        best = (-1.0, float(cands[0]))
        for t in cands:
            preds = np.concatenate([decode_aasm_morph(scores[r], float(t)) for r in cal_nights])
            f1 = float(f1_score(cy, preds, zero_division=0))
            if f1 > best[0]:
                best = (f1, float(t))
        return dict(mode='aasm_morph', threshold=best[1], cal_f1=best[0])
    if mode == 'hysteresis':
        best = (-1.0, float(cands[0]), ALPHAS[0])
        # Tie-break: highest alpha first (ALPHAS is descending), then first grid index.
        for alpha in ALPHAS:
            for t in cands:
                preds = np.concatenate([decode_hysteresis(scores[r], float(t), alpha) for r in cal_nights])
                f1 = float(f1_score(cy, preds, zero_division=0))
                if f1 > best[0]:
                    best = (f1, float(t), float(alpha))
        return dict(mode='hysteresis', threshold=best[1], alpha=best[2], cal_f1=best[0])
    raise ValueError(mode)


def decode_night(s, params):
    if params['mode'] == 'pointwise':
        return (s >= params['threshold']).astype(np.int8)
    if params['mode'] == 'aasm_morph':
        return decode_aasm_morph(s, params['threshold'])
    if params['mode'] == 'hysteresis':
        return decode_hysteresis(s, params['threshold'], params['alpha'])
    raise ValueError(params['mode'])


def main():
    t0 = time.time()
    OUT_REPORT.mkdir(parents=True, exist_ok=True)
    OUT_ART.mkdir(parents=True, exist_ok=True)
    Y = {r: load_y(r) for r in NIGHTS}
    STG = {r: load_stages(r) for r in NIGHTS}

    candidates = [
        ('C_pointwise', 'prob', 'none', 'pointwise'),
        ('C_wake_mask', 'prob', 'wake', 'pointwise'),
        ('C_smooth3', 'prob', 'smooth3', 'pointwise'),
        ('C_aasm_morph', 'prob', 'none', 'aasm_morph'),
        ('C_hysteresis_aasm', 'prob', 'none', 'hysteresis'),
        ('C_smooth3_hysteresis', 'prob', 'smooth3', 'hysteresis'),
        ('C_wake_hysteresis', 'prob', 'wake', 'hysteresis'),
        ('C_logit_hysteresis', 'logit', 'none', 'hysteresis'),
    ]

    summary = dict(
        created_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        script='experiments/neural_decoding.py',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        plan_sha256=hashlib.sha256((OUT_REPORT / 'PLAN.md').read_bytes()).hexdigest(),
        versions=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            pandas=pd.__version__,
            scipy=scipy.__version__,
            sklearn=sklearn.__version__,
        ),
        alphas=list(ALPHAS),
        protocols={},
    )

    for proto in ('v1', 'lono'):
        cfg, sha = load_protocol(proto)
        folds = cfg['folds']
        # Verify on fit nights only that annotated Wake (stage index 1 == '0') has 0 positive seconds.
        for f in folds:
            wake_pos = sum(int(((STG[r] == 1) & (Y[r] == 1)).sum()) for r in f['fit'])
            assert wake_pos == 0, f"{proto} fold {f['fold']} has {wake_pos} positive fit seconds in Wake"

        fold_parts = {}
        fold_epochs = {}
        for f in folds:
            parts, epochs = load_candidate_c_parts(proto, f, Y)
            fold_parts[f['fold']] = parts
            fold_epochs[f['fold']] = epochs

        proto_res = {}
        base_nights = None
        print(f'\n=== {proto.upper()} ===', flush=True)
        for name, comb, pre, dec in candidates:
            rows, fres = [], []
            for f in folds:
                fid = f['fold']
                scores = score_dict_prob_mean(fold_parts[fid]) if comb == 'prob' else score_dict_logit_mean(fold_parts[fid])
                if pre == 'wake':
                    scores = apply_wake_mask(scores, STG)
                elif pre == 'smooth3':
                    scores = apply_smooth3(scores)
                params = calibrate_decoder(f, scores, Y, dec)
                ys = np.concatenate([Y[r] for r in f['validation']])
                ss = np.concatenate([scores[r] for r in f['validation']])
                ps = np.concatenate([decode_night(scores[r], params) for r in f['validation']])
                fres.append(dict(
                    fold=fid,
                    calibration_nights=f['calibration'],
                    validation_nights=f['validation'],
                    chosen_epochs=fold_epochs[fid],
                    decoder=params,
                    **metrics(ys, ps, ss),
                ))
                for r in f['validation']:
                    pr = decode_night(scores[r], params)
                    rows.append(pd.DataFrame(dict(
                        record=r,
                        second=np.arange(len(Y[r]), dtype=np.int32),
                        fold=fid,
                        target=Y[r],
                        score=scores[r].astype(np.float32),
                        prediction=pr,
                    )))
            df = pd.concat(rows, ignore_index=True)
            df.to_csv(OUT_ART / f'{proto}_{name}.csv.gz', index=False)
            pooled = metrics(df['target'].values, df['prediction'].values, df['score'].values)
            per_night = {
                int(r): metrics(g['target'].values, g['prediction'].values, g['score'].values)
                for r, g in df.groupby('record')
            }
            ev = event_diagnostics(df, STG)
            if base_nights is None:
                base_nights = per_night
            improved = sum(per_night[r]['f1'] > base_nights[r]['f1'] for r in per_night)
            regressed = sum(per_night[r]['f1'] < base_nights[r]['f1'] for r in per_night)
            proto_res[name] = dict(
                name=name,
                combination=comb,
                preprocess=pre,
                decoder_mode=dec,
                pooled=pooled,
                folds=fres,
                per_night=per_night,
                events=ev,
                nights_improved_vs_control=int(improved),
                nights_regressed_vs_control=int(regressed),
            )
            print(
                f"{name:22s} F1={pooled['f1']:.5f} P={pooled['precision']:.5f} R={pooled['recall']:.5f} "
                f"AP={pooled['average_precision']:.5f} imp={improved}/10 short_miss={ev['short_missed']} "
                f"FA_runs={ev['false_alarm_runs']} ov_fp={ev['overlap_overpredicted_seconds']}",
                flush=True,
            )
        summary['protocols'][proto] = dict(protocol_sha256=sha, results=proto_res)

    summary['runtime_seconds'] = round(time.time() - t0, 2)
    (OUT_REPORT / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {OUT_REPORT / 'summary.json'} in {summary['runtime_seconds']}s", flush=True)


if __name__ == '__main__':
    main()
