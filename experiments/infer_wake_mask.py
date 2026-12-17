"""Zero-recalibration inference-only Wake masking & exact-PR thresholding on frozen Candidate C (Approach 35).

Usage:
  .venv/bin/python experiments/infer_wake_mask.py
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
OUT_REPORT = ROOT / 'reports/infer_wake_mask'
OUT_ART = ROOT / 'artifacts/infer_wake_mask'
NIGHTS = tuple(range(10))
STAGES = ('-1', '0', '1', '2', '3', '4')
WAKE_IDX = 1  # STAGES[1] == '0' (Wake)
PLATEAU_TOL = 0.002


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


def f1_curve_over_grid(y, score, cands):
    """Exact >= rule F1 for every sorted unique threshold in cands."""
    order = np.argsort(score, kind='stable')
    s = score[order]
    cpos = np.concatenate([[0], np.cumsum(y[order])])
    first = np.searchsorted(s, cands, side='left')
    pp = len(s) - first
    tp = cpos[-1] - cpos[first]
    denom = pp + cpos[-1]
    return np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1), 0.0)


def maximize_f1_over_grid(y, score, cands):
    """Exact >= rule, first-max tie-break over sorted unique candidate thresholds."""
    f = f1_curve_over_grid(y, score, cands)
    idx = int(np.argmax(f))
    return float(cands[idx]), float(f[idx]), int(len(cands))


def calibrate_pointwise(y, score):
    """Shared 201-quantile grid, >= rule, first-max tie-break."""
    cands = np.unique(np.quantile(score, np.linspace(0.0, 1.0, 201)))
    thr, cf, _ = maximize_f1_over_grid(y, score, cands)
    return thr, cf


def runs(b):
    d = np.diff(np.concatenate([[0], b.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def decode_infer_wake_gap1(s, st, thr):
    nw = st != WAKE_IDX
    b = ((s >= thr) & nw).astype(np.int8)
    if len(b) >= 3:
        gap1 = (b[:-2] == 1) & (b[1:-1] == 0) & (b[2:] == 1) & nw[1:-1]
        b[1:-1][gap1] = 1
    return b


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


def load_candidate_c_scores(proto, fold, Y):
    """Exact frozen Candidate C 5-seed ensemble probabilities with calibration-only epoch selection."""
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
    fams = list(parts)
    scores = {r: sum(parts[m][r] for m in fams) / len(fams) for r in parts[fams[0]]}
    return scores, chosen_epochs


def calibrate_candidate(fold, scores, Y, mode):
    """Select threshold strictly on UNMASKED calibration nights."""
    cal_nights = fold['calibration']
    cy = np.concatenate([Y[r] for r in cal_nights])
    cs = np.concatenate([scores[r] for r in cal_nights])

    if mode in ('pointwise', 'infer_wake_mask', 'infer_wake_gap1'):
        cands = np.unique(np.quantile(cs, np.linspace(0.0, 1.0, 201)))
        thr, cf, n_grid = maximize_f1_over_grid(cy, cs, cands)
        return dict(mode=mode, threshold=thr, cal_f1=cf, grid_size=n_grid)

    if mode == 'exact_pr_infer_wake_mask':
        cands = np.unique(cs)
        thr, cf, n_grid = maximize_f1_over_grid(cy, cs, cands)
        return dict(mode=mode, threshold=thr, cal_f1=cf, grid_size=n_grid)

    if mode == 'exact_pr_plateau_infer_wake':
        cands = np.unique(cs)
        f = f1_curve_over_grid(cy, cs, cands)
        max_f = float(f.max())
        plateau = cands[f >= max_f - PLATEAU_TOL]
        thr = float(np.median(plateau))
        cf = float(f1_score(cy, (cs >= thr).astype(np.int8), zero_division=0))
        return dict(
            mode=mode,
            threshold=thr,
            cal_f1=cf,
            cal_max_f1=max_f,
            plateau_size=int(len(plateau)),
            plateau_min=float(plateau[0]),
            plateau_max=float(plateau[-1]),
            grid_size=int(len(cands)),
        )

    if mode == 'macro_cal_exact_pr_infer_wake':
        night_thrs = []
        for r in cal_nights:
            cands_r = np.unique(scores[r])
            thr_r, _, _ = maximize_f1_over_grid(Y[r], scores[r], cands_r)
            night_thrs.append(thr_r)
        thr = float(np.mean(night_thrs))
        cf = float(f1_score(cy, (cs >= thr).astype(np.int8), zero_division=0))
        return dict(
            mode=mode,
            threshold=thr,
            cal_f1=cf,
            per_cal_night_thresholds=night_thrs,
        )

    raise ValueError(mode)


def decode_night(s, st, params):
    mode = params['mode']
    thr = params['threshold']
    if mode == 'pointwise':
        return (s >= thr).astype(np.int8), s
    sm = np.where(st == WAKE_IDX, 0.0, s)
    if mode in (
        'infer_wake_mask',
        'exact_pr_infer_wake_mask',
        'exact_pr_plateau_infer_wake',
        'macro_cal_exact_pr_infer_wake',
    ):
        return ((s >= thr) & (st != WAKE_IDX)).astype(np.int8), sm
    if mode == 'infer_wake_gap1':
        return decode_infer_wake_gap1(s, st, thr), sm
    raise ValueError(mode)


def main():
    t0 = time.time()
    OUT_REPORT.mkdir(parents=True, exist_ok=True)
    OUT_ART.mkdir(parents=True, exist_ok=True)
    Y = {r: load_y(r) for r in NIGHTS}
    STG = {r: load_stages(r) for r in NIGHTS}

    candidates = [
        ('C_pointwise', 'pointwise'),
        ('C_infer_wake_mask', 'infer_wake_mask'),
        ('C_exact_pr_infer_wake_mask', 'exact_pr_infer_wake_mask'),
        ('C_infer_wake_gap1', 'infer_wake_gap1'),
        ('C_exact_pr_plateau_infer_wake', 'exact_pr_plateau_infer_wake'),
        ('C_macro_cal_exact_pr_infer_wake', 'macro_cal_exact_pr_infer_wake'),
    ]

    summary = {
        'approach': 35,
        'title': 'Zero-recalibration inference-only Wake masking and exact-PR thresholding on frozen Candidate C',
        'script': 'experiments/infer_wake_mask.py',
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'versions': {
            'python': platform.python_version(),
            'numpy': np.__version__,
            'pandas': pd.__version__,
            'scipy': scipy.__version__,
            'scikit_learn': sklearn.__version__,
        },
        'threads': 2,
        'protocols': {},
    }

    for proto in ('v1', 'lono'):
        cfg, proto_sha = load_protocol(proto)
        folds = cfg['folds']
        fold_scores = {}
        fold_epochs = {}
        fit_wake_pos = {}
        for fold in folds:
            fid = fold['fold']
            scores, epochs = load_candidate_c_scores(proto, fold, Y)
            fold_scores[fid] = scores
            fold_epochs[fid] = epochs
            fit_wake_pos[str(fid)] = int(sum(Y[r][STG[r] == WAKE_IDX].sum() for r in fold['fit']))
            assert fit_wake_pos[str(fid)] == 0, f'Unexpected wake positives in {proto} fold {fid}'

        proto_out = {
            'config': 'configs/cv.json' if proto == 'v1' else 'configs/lono_v1.json',
            'protocol_sha256': proto_sha,
            'fit_wake_positive_seconds': fit_wake_pos,
            'chosen_epochs': {str(k): v for k, v in fold_epochs.items()},
            'candidates': {},
        }

        for name, mode in candidates:
            rows = []
            fold_params = {}
            for fold in folds:
                fid = fold['fold']
                scores = fold_scores[fid]
                params = calibrate_candidate(fold, scores, Y, mode)
                fold_params[str(fid)] = params
                for r in fold['validation']:
                    pred, eval_score = decode_night(scores[r], STG[r], params)
                    n = len(Y[r])
                    rows.append(pd.DataFrame({
                        'record': np.full(n, r, dtype=np.int16),
                        'second': np.arange(n, dtype=np.int32),
                        'fold': np.full(n, fid, dtype=np.int8),
                        'target': Y[r],
                        'score': eval_score.astype(np.float64),
                        'prediction': pred,
                    }))
            df = pd.concat(rows, ignore_index=True).sort_values(['record', 'second']).reset_index(drop=True)
            assert len(df) == 281520, len(df)
            csv_path = OUT_ART / f'{proto}_{name}.csv'
            df.to_csv(csv_path, index=False)

            pooled = metrics(df['target'].values, df['prediction'].values, df['score'].values)
            per_fold = {
                str(f): metrics(g['target'].values, g['prediction'].values, g['score'].values)
                for f, g in df.groupby('fold')
            }
            per_night = {
                str(r): metrics(g['target'].values, g['prediction'].values, g['score'].values)
                for r, g in df.groupby('record')
            }
            diag = event_diagnostics(df, STG)
            proto_out['candidates'][name] = {
                'mode': mode,
                'pooled': pooled,
                'per_fold': per_fold,
                'per_night': per_night,
                'fold_params': fold_params,
                'diagnostics': diag,
                'prediction_csv_sha256': hashlib.sha256(csv_path.read_bytes()).hexdigest(),
            }
            print(
                f"[{proto:4s}] {name:32s} F1={pooled['f1']:.5f} P={pooled['precision']:.5f} "
                f"R={pooled['recall']:.5f} AP={pooled['average_precision']:.5f} "
                f"short_miss={diag['short_missed']} FA_runs={diag['false_alarm_runs']} "
                f"overlap_fp={diag['overlap_overpredicted_seconds']}"
            )
        summary['protocols'][proto] = proto_out

    summary['runtime_seconds'] = round(time.time() - t0, 3)
    (OUT_REPORT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f"Done in {summary['runtime_seconds']}s -> {OUT_REPORT / 'summary.json'}")


if __name__ == '__main__':
    main()
