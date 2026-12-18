"""Calibration-only neural score fusion, multi-checkpoint ensembling & light temporal smoothing (Approach 36).

Usage:
  .venv/bin/python experiments/neural_score_fusion.py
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
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT.parent.parent if ROOT.parent.name == '.worktrees' else ROOT
RAW = MAIN / 'beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data'
DATA = MAIN / 'reports/supervised/cache'
NEURAL_CACHE = MAIN / '.worktrees/fullnight-neural/reports/fullnight_neural/cache/followup/neural'
FINAL_CFGS = json.loads((MAIN / 'reports/fullnight_neural/final_configs.json').read_text())['chosen']
OUT_REPORT = ROOT / 'reports/neural_score_fusion'
OUT_ART = ROOT / 'artifacts/neural_score_fusion'
NIGHTS = tuple(range(10))
STAGES = ('-1', '0', '1', '2', '3', '4')
WAKE_IDX = 1  # STAGES[1] == '0' (Wake)
EPS = 1e-6
TEMP_BOUNDS = (0.25, 5.0)
KERNEL_3 = np.array([0.25, 0.50, 0.25], dtype=np.float64)
KERNEL_5 = np.array([0.10, 0.20, 0.40, 0.20, 0.10], dtype=np.float64)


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


def safe_logit(p):
    pc = np.clip(p, EPS, 1.0 - EPS)
    return np.log(pc / (1.0 - pc))


def smooth_night(s, kernel):
    pad = len(kernel) // 2
    padded = np.pad(s, pad_width=pad, mode='reflect')
    return np.convolve(padded, kernel, mode='valid').astype(np.float64)


def fit_temperature(y, p):
    """Fit scalar temperature T in TEMP_BOUNDS minimizing binary NLL on calibration nights."""
    z = safe_logit(p)
    yf = y.astype(np.float64)

    def nll(t):
        zt = z / t
        return float(np.mean(np.logaddexp(0.0, zt) - yf * zt))

    res = minimize_scalar(nll, bounds=TEMP_BOUNDS, method='bounded', options={'xatol': 1e-8})
    t_opt = float(res.x)
    return t_opt, float(nll(1.0)), float(nll(t_opt))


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


def load_arch_banks(proto, fold, Y):
    """Load exact frozen 5-seed per-architecture probability banks for one fold."""
    best_parts, chosen_epochs, ckpt16_32_parts = {}, {}, {}
    fold_dir = NEURAL_CACHE / f"{proto}_fold{fold['fold']}"
    cal_nights = fold['calibration']
    cy = np.concatenate([Y[r] for r in cal_nights])
    for fam, cfg in FINAL_CFGS.items():
        arrs = [np.load(fold_dir / f'{cfg}_s{s}.npz') for s in range(5)]
        bank = {}
        for k in arrs[0].files:
            e, r = map(int, k[1:].split('_'))
            bank.setdefault(e, {})[r] = np.mean([a[k] for a in arrs], axis=0).astype(np.float64)
        best_e, best_cf = None, -1.0
        for e in sorted(bank):
            cs = np.concatenate([bank[e][r] for r in cal_nights])
            _, cf = calibrate_pointwise(cy, cs)
            if cf > best_cf:
                best_cf, best_e = cf, e
        best_parts[fam] = bank[best_e]
        chosen_epochs[fam] = int(best_e)
        ckpt16_32_parts[fam] = {r: 0.5 * (bank[16][r] + bank[32][r]) for r in bank[32]}
    return best_parts, chosen_epochs, ckpt16_32_parts


def build_variant_scores(fold, best_parts, ckpt16_32_parts, Y):
    """Build per-night scores and calibration-only parameters for all 9 variants."""
    fams = list(best_parts)
    nights_in_fold = list(best_parts[fams[0]])
    cal_nights = fold['calibration']
    cy = np.concatenate([Y[r] for r in cal_nights])

    # 1. Raw Candidate C equal probability mean
    c_scores = {r: sum(best_parts[m][r] for m in fams) / len(fams) for r in nights_in_fold}

    # 2. Per-architecture calibration-only temperature scaling (Guo et al. 2017)
    temps, nll_before, nll_after = {}, {}, {}
    temp_parts = {}
    for m in fams:
        cm = np.concatenate([best_parts[m][r] for r in cal_nights])
        tm, b0, b1 = fit_temperature(cy, cm)
        temps[m] = tm
        nll_before[m] = b0
        nll_after[m] = b1
        temp_parts[m] = {r: expit(safe_logit(best_parts[m][r]) / tm).astype(np.float64) for r in nights_in_fold}
    temp_scores = {r: sum(temp_parts[m][r] for m in fams) / len(fams) for r in nights_in_fold}

    # 3. Equal unstandardized log-odds (logit) mean across architectures (Kittler et al. 1998)
    logit_scores = {
        r: expit(sum(safe_logit(best_parts[m][r]) for m in fams) / len(fams)).astype(np.float64)
        for r in nights_in_fold
    }

    # 4 & 5. Light continuous probability smoothing on Candidate C
    smooth3_scores = {r: smooth_night(c_scores[r], KERNEL_3) for r in nights_in_fold}
    smooth5_scores = {r: smooth_night(c_scores[r], KERNEL_5) for r in nights_in_fold}

    # 6. Multi-checkpoint (e16 + e32) equal ensemble (Huang et al. 2017)
    ckpt_scores = {r: sum(ckpt16_32_parts[m][r] for m in fams) / len(fams) for r in nights_in_fold}

    # 7. Temperature-scaled fusion + light 3s smoothing
    temp_smooth3_scores = {r: smooth_night(temp_scores[r], KERNEL_3) for r in nights_in_fold}

    meta = dict(temperatures=temps, nll_before=nll_before, nll_after=nll_after)
    return {
        'C_pointwise': (c_scores, '201q', False, {}),
        'C_infer_wake_mask': (c_scores, '201q', True, {}),
        'C_temp_scaled_infer_wake': (temp_scores, '201q', True, meta),
        'C_logit_mean_infer_wake': (logit_scores, '201q', True, {}),
        'C_smooth3_infer_wake': (smooth3_scores, '201q', True, {}),
        'C_smooth5_infer_wake': (smooth5_scores, '201q', True, {}),
        'C_ckpt_e16_e32_infer_wake': (ckpt_scores, '201q', True, {}),
        'C_temp_smooth3_infer_wake': (temp_smooth3_scores, '201q', True, meta),
        'C_temp_scaled_exact_pr_infer_wake': (temp_scores, 'exact_pr', True, meta),
    }


def calibrate_threshold(fold, scores, Y, grid_mode):
    cal_nights = fold['calibration']
    cy = np.concatenate([Y[r] for r in cal_nights])
    cs = np.concatenate([scores[r] for r in cal_nights])
    if grid_mode == '201q':
        cands = np.unique(np.quantile(cs, np.linspace(0.0, 1.0, 201)))
    elif grid_mode == 'exact_pr':
        cands = np.unique(cs)
    else:
        raise ValueError(grid_mode)
    thr, cf, n_grid = maximize_f1_over_grid(cy, cs, cands)
    return dict(grid_mode=grid_mode, threshold=thr, cal_f1=cf, grid_size=n_grid)


def main():
    t0 = time.time()
    OUT_REPORT.mkdir(parents=True, exist_ok=True)
    OUT_ART.mkdir(parents=True, exist_ok=True)
    Y = {r: load_y(r) for r in NIGHTS}
    STG = {r: load_stages(r) for r in NIGHTS}

    candidate_names = [
        'C_pointwise',
        'C_infer_wake_mask',
        'C_temp_scaled_infer_wake',
        'C_logit_mean_infer_wake',
        'C_smooth3_infer_wake',
        'C_smooth5_infer_wake',
        'C_ckpt_e16_e32_infer_wake',
        'C_temp_smooth3_infer_wake',
        'C_temp_scaled_exact_pr_infer_wake',
    ]

    summary = {
        'approach': 36,
        'title': 'Calibration-only neural score fusion, multi-checkpoint ensembling & light temporal smoothing on frozen Candidate C',
        'script': 'experiments/neural_score_fusion.py',
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'versions': {
            'python': platform.python_version(),
            'numpy': np.__version__,
            'pandas': pd.__version__,
            'scipy': scipy.__version__,
            'scikit_learn': __import__('sklearn').__version__,
        },
        'constants': {
            'eps': EPS,
            'temp_bounds': list(TEMP_BOUNDS),
            'kernel_3': KERNEL_3.tolist(),
            'kernel_5': KERNEL_5.tolist(),
        },
        'protocols': {},
    }

    for proto in ('v1', 'lono'):
        cfg, proto_sha = load_protocol(proto)
        fold_banks = {}
        fold_epochs = {}
        fit_wake_pos = {}
        for fold in cfg['folds']:
            f_idx = int(fold['fold'])
            wpos = sum(int(((STG[r] == WAKE_IDX) & (Y[r] == 1)).sum()) for r in fold['fit'])
            assert wpos == 0, f'Non-zero Wake positives in {proto} fold {f_idx} fit nights: {wpos}'
            fit_wake_pos[f_idx] = wpos
            best_parts, chosen_epochs, ckpt16_32_parts = load_arch_banks(proto, fold, Y)
            fold_banks[f_idx] = build_variant_scores(fold, best_parts, ckpt16_32_parts, Y)
            fold_epochs[f_idx] = chosen_epochs

        proto_out = {
            'config': f"configs/{'cv.json' if proto == 'v1' else 'lono_v1.json'}",
            'protocol_sha256': proto_sha,
            'chosen_epochs_per_fold': fold_epochs,
            'fit_wake_positives_per_fold': fit_wake_pos,
            'candidates': {},
        }

        for name in candidate_names:
            rows = []
            fold_meta = {}
            for fold in cfg['folds']:
                f_idx = int(fold['fold'])
                scores, grid_mode, wake_mask, extra = fold_banks[f_idx][name]
                cal_info = calibrate_threshold(fold, scores, Y, grid_mode)
                thr = cal_info['threshold']
                fold_meta[f_idx] = {**cal_info, 'wake_mask': wake_mask, **extra}
                for r in fold['validation']:
                    s = scores[r]
                    st = STG[r]
                    if wake_mask:
                        pred = ((s >= thr) & (st != WAKE_IDX)).astype(np.int8)
                        eval_score = np.where(st == WAKE_IDX, 0.0, s)
                    else:
                        pred = (s >= thr).astype(np.int8)
                        eval_score = s
                    y = Y[r]
                    rows.append(pd.DataFrame({
                        'record': np.full(len(y), r, dtype=np.int16),
                        'fold': np.full(len(y), f_idx, dtype=np.int16),
                        'second': np.arange(len(y), dtype=np.int32),
                        'target': y,
                        'score': eval_score.astype(np.float64),
                        'raw_score': s.astype(np.float64),
                        'prediction': pred,
                    }))
            df = pd.concat(rows, ignore_index=True).sort_values(['record', 'second']).reset_index(drop=True)
            assert len(df) == 281520
            csv_path = OUT_ART / f'{proto}_{name}.csv'
            df.to_csv(csv_path, index=False)

            pooled = metrics(df['target'].values, df['prediction'].values, df['score'].values)
            by_fold = {
                int(f): metrics(g['target'].values, g['prediction'].values, g['score'].values)
                for f, g in df.groupby('fold')
            }
            by_night = {
                int(r): metrics(g['target'].values, g['prediction'].values, g['score'].values)
                for r, g in df.groupby('record')
            }
            ev_diag = event_diagnostics(df, STG)

            proto_out['candidates'][name] = {
                'pooled': pooled,
                'by_fold': by_fold,
                'by_night': by_night,
                'event_diagnostics': ev_diag,
                'calibration': fold_meta,
                'prediction_csv': str(csv_path.relative_to(ROOT)),
                'prediction_sha256': hashlib.sha256(csv_path.read_bytes()).hexdigest(),
            }
        summary['protocols'][proto] = proto_out

    # Add comparisons vs C_pointwise and C_infer_wake_mask
    for proto in ('v1', 'lono'):
        cands = summary['protocols'][proto]['candidates']
        base_c = cands['C_pointwise']
        base_w = cands['C_infer_wake_mask']
        for name, info in cands.items():
            for ref_label, ref in (('vs_C_pointwise', base_c), ('vs_C_infer_wake_mask', base_w)):
                deltas = {r: info['by_night'][r]['f1'] - ref['by_night'][r]['f1'] for r in NIGHTS}
                imp = sum(1 for d in deltas.values() if d > 1e-12)
                tie = sum(1 for d in deltas.values() if abs(d) <= 1e-12)
                reg = sum(1 for d in deltas.values() if d < -1e-12)
                info[ref_label] = {
                    'pooled_f1_delta': info['pooled']['f1'] - ref['pooled']['f1'],
                    'pooled_ap_delta': info['pooled']['average_precision'] - ref['pooled']['average_precision'],
                    'nights_improved_tied_regressed': f'{imp}/{tie}/{reg}',
                    'worst_night_delta': float(min(deltas.values())),
                    'best_night_delta': float(max(deltas.values())),
                    'per_night_f1_delta': {int(r): float(deltas[r]) for r in NIGHTS},
                }

    summary['runtime_seconds'] = round(time.time() - t0, 3)
    out_json = OUT_REPORT / 'summary.json'
    out_json.write_text(json.dumps(summary, indent=2) + '\n')
    print(f"Done in {summary['runtime_seconds']} s -> {out_json}")
    for proto in ('v1', 'lono'):
        print(f"\n=== {proto.upper()} ===")
        for name in candidate_names:
            c = summary['protocols'][proto]['candidates'][name]
            p = c['pooled']
            d_w = c['vs_C_infer_wake_mask']
            ed = c['event_diagnostics']
            print(
                f"{name:35s} F1={p['f1']:.5f} (dW={d_w['pooled_f1_delta']:+.5f}, {d_w['nights_improved_tied_regressed']}, "
                f"worst={d_w['worst_night_delta']:+.4f}) P={p['precision']:.5f} R={p['recall']:.5f} "
                f"AP={p['average_precision']:.5f} short={ed['short_missed']} FA={ed['false_alarm_runs']} ovFP={ed['overlap_overpredicted_seconds']}"
            )


if __name__ == '__main__':
    main()
