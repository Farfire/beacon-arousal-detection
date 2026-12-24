"""Evaluate Approach 39 (5-Seed TCN-Only Onset-Contrast Upgrade & Multi-Window Ablation).

Evaluates all 12 preregistered variants (4 frozen controls + 4 5-seed TCN_onset15
variants + 4 5-seed TCN_onset5_15 variants) across all 281,520 labelled seconds
under both V1 (configs/cv.json) and LONO (configs/lono_v1.json). Saves per-night
prediction CSVs to artifacts/tcn_onset_5seed/preds/ (git-ignored) and aggregate
metrics + temperature diagnostics to reports/tcn_onset_5seed/summary.json.

Usage:
  .venv/bin/python experiments/tcn_onset_5seed_eval.py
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
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT.parent.parent if ROOT.parent.name == '.worktrees' else ROOT
RAW = MAIN / 'beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data'
DATA = MAIN / 'reports/supervised/cache'


def resolve_path(candidates, label: str) -> Path:
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f'{label} not found in {candidates}')


NEURAL_CACHE = resolve_path([
    MAIN / '.git/worktree-archive/experiment--2026-12-11-fullnight-neural/reports/fullnight_neural/cache/followup/neural',
    MAIN / '.worktrees/fullnight-neural/reports/fullnight_neural/cache/followup/neural',
], 'Frozen Candidate C neural cache')

APPROACH38_MODELS = resolve_path([
    MAIN / '.git/worktree-archive/experiment--2026-12-20-onset-contrast-neural/artifacts/onset_contrast_neural/models',
    MAIN / '.worktrees/onset-contrast-neural/artifacts/onset_contrast_neural/models',
], 'Archived Approach 38 onset15 s0/s1 models')

NEW_MODELS = ROOT / 'artifacts/tcn_onset_5seed/models'
FINAL_CFGS = json.loads((MAIN / 'reports/fullnight_neural/final_configs.json').read_text())['chosen']
OUT_REPORT = ROOT / 'reports/tcn_onset_5seed'
OUT_PREDS = ROOT / 'artifacts/tcn_onset_5seed/preds'

NIGHTS = tuple(range(10))
STAGES = ('-1', '0', '1', '2', '3', '4')
WAKE_IDX = 1
EPS = 1e-6
TEMP_BOUNDS = (0.25, 5.0)
FIXED_EPOCH = 32


def load_protocol(name: str):
    path = ROOT / 'configs' / ('cv.json' if name == 'v1' else 'lono_v1.json')
    return json.loads(path.read_text()), hashlib.sha256(path.read_bytes()).hexdigest()


def load_y(r: int) -> np.ndarray:
    p = DATA / f'target_{r}.npy'
    return np.load(p if p.exists() else RAW / f'target_{r}.npy').astype(np.int8)


def load_stages(r: int) -> np.ndarray:
    for p in (DATA / f'enriched_v1_{r}.npy', DATA / f'enriched_v1_{r}_0.npy'):
        if p.exists():
            x = np.load(p)
            assert x.shape[1] == 126 and np.isfinite(x).all()
            return x[:, 120:].argmax(1).astype(np.int8)
    raise FileNotFoundError(r)


def safe_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, EPS, 1.0 - EPS)
    return np.log(pc / (1.0 - pc))


def fit_temperature(y: np.ndarray, p: np.ndarray):
    z = safe_logit(p)
    yf = y.astype(np.float64)

    def nll(t):
        zt = z / t
        return float(np.mean(np.logaddexp(0.0, zt) - yf * zt))

    res = minimize_scalar(nll, bounds=TEMP_BOUNDS, method='bounded', options={'xatol': 1e-8})
    t_opt = float(res.x)
    return t_opt, float(nll(1.0)), float(nll(t_opt))


def f1_curve_over_grid(y: np.ndarray, score: np.ndarray, cands: np.ndarray) -> np.ndarray:
    order = np.argsort(score, kind='stable')
    s = score[order]
    cpos = np.concatenate([[0], np.cumsum(y[order])])
    first = np.searchsorted(s, cands, side='left')
    pp = len(s) - first
    tp = cpos[-1] - cpos[first]
    denom = pp + cpos[-1]
    return np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1), 0.0)


def calibrate_201(y: np.ndarray, score: np.ndarray):
    cands = np.unique(np.quantile(score, np.linspace(0.0, 1.0, 201)))
    f = f1_curve_over_grid(y, score, cands)
    idx = int(np.argmax(f))
    return float(cands[idx]), float(f[idx])


def calibrate_exact_pr(y: np.ndarray, score: np.ndarray):
    cands = np.unique(score)
    f = f1_curve_over_grid(y, score, cands)
    idx = int(np.argmax(f))
    return float(cands[idx]), float(f[idx])


def runs(b: np.ndarray):
    d = np.diff(np.concatenate([[0], b.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def metrics(y: np.ndarray, pred: np.ndarray, score=None) -> dict:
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


def event_diagnostics(df: pd.DataFrame, stages: dict) -> dict:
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


def load_fold_banks(proto: str, fold: dict, Y: dict):
    """Load frozen Candidate C (5-seed), archived onset15 s0/s1, and new s2..s4 + onset5_15 s0..s4."""
    fold_tag = f"{proto}_fold{fold['fold']}"
    fold_dir_c = NEURAL_CACHE / fold_tag
    fold_dir_a38 = APPROACH38_MODELS / fold_tag
    fold_dir_new = NEW_MODELS / fold_tag
    cal_nights = fold['calibration']
    cy = np.concatenate([Y[r] for r in cal_nights])

    c_best_parts = {}
    tcn_base_s04_e32 = {}
    for fam, cfg in FINAL_CFGS.items():
        arrs5 = [np.load(fold_dir_c / f'{cfg}_s{s}.npz') for s in range(5)]
        bank = {}
        for k in arrs5[0].files:
            e, r = map(int, k[1:].split('_'))
            bank.setdefault(e, {})[r] = np.mean([a[k] for a in arrs5], axis=0).astype(np.float64)
        best_e, best_cf = None, -1.0
        for e in sorted(bank):
            cs = np.concatenate([bank[e][r] for r in cal_nights])
            _, cf = calibrate_201(cy, cs)
            if cf > best_cf:
                best_cf, best_e = cf, e
        c_best_parts[fam] = bank[best_e]
        if fam == 'tcn':
            tcn_base_s04_e32 = bank[FIXED_EPOCH]

    a38_s01 = [np.load(fold_dir_a38 / f'tcn_onset15_rankgauss_L256_bcepwsqrt_d0.1_s{s}.npz') for s in (0, 1)]
    new_s24 = [np.load(fold_dir_new / f'tcn_onset15_rankgauss_L256_bcepwsqrt_d0.1_s{s}.npz') for s in (2, 3, 4)]
    onset15_all5 = a38_s01 + new_s24
    nights_in_fold = sorted({int(k.split('_')[1]) for k in a38_s01[0].files if k.startswith(f'e{FIXED_EPOCH}_')})

    tcn_onset15_s01 = {
        r: np.mean([a[f'e{FIXED_EPOCH}_{r}'] for a in a38_s01], axis=0).astype(np.float64)
        for r in nights_in_fold
    }
    tcn_onset15_s04 = {
        r: np.mean([a[f'e{FIXED_EPOCH}_{r}'] for a in onset15_all5], axis=0).astype(np.float64)
        for r in nights_in_fold
    }

    onset5_15_all5 = [
        np.load(fold_dir_new / f'tcn_onset5_15_rankgauss_L256_bcepwsqrt_d0.1_s{s}.npz')
        for s in range(5)
    ]
    tcn_onset5_15_s04 = {
        r: np.mean([a[f'e{FIXED_EPOCH}_{r}'] for a in onset5_15_all5], axis=0).astype(np.float64)
        for r in nights_in_fold
    }

    return c_best_parts, tcn_base_s04_e32, tcn_onset15_s01, tcn_onset15_s04, tcn_onset5_15_s04


VARIANT_SPECS = [
    ('TCN_base_s04', '201', False),
    ('C_pointwise', '201', False),
    ('C_infer_wake_mask', '201', True),
    ('TCN_onset15_s01', '201', False),
    ('TCN_onset15_s04', '201', False),
    ('C_replace_tcn_onset15_5seed_pointwise', '201', False),
    ('C_replace_tcn_onset15_5seed_infer_wake', '201', True),
    ('C_replace_tcn_onset15_5seed_exact_pr_infer_wake', 'exact_pr', True),
    ('TCN_onset5_15_s04', '201', False),
    ('C_replace_tcn_onset5_15_5seed_infer_wake', '201', True),
    ('C_replace_tcn_both_onset_5seed_infer_wake', '201', True),
    ('C_replace_tcn_onset5_15_5seed_exact_pr_infer_wake', 'exact_pr', True),
]


def evaluate_protocol(proto: str, Y: dict, stages: dict) -> dict:
    cfg, proto_sha = load_protocol(proto)
    rows_by_var = {name: [] for name, _, _ in VARIANT_SPECS}
    folds_by_var = {name: [] for name, _, _ in VARIANT_SPECS}
    temp_diag = {k: [] for k in ('TCN_base_s04', 'TCN_onset15_s01', 'TCN_onset15_s04', 'TCN_onset5_15_s04')}

    for fold in cfg['folds']:
        cal_nights = fold['calibration']
        val_nights = fold['validation']
        c_best, tcn_base5, o15_2, o15_5, o515_5 = load_fold_banks(proto, fold, Y)
        nights_in_fold = list(c_best['tcn'].keys())
        cy = np.concatenate([Y[r] for r in cal_nights])

        c_5seed = {r: (c_best['gru'][r] + c_best['tcn'][r] + c_best['unet'][r]) / 3.0 for r in nights_in_fold}
        c_rep_o15 = {r: (c_best['gru'][r] + o15_5[r] + c_best['unet'][r]) / 3.0 for r in nights_in_fold}
        c_rep_o515 = {r: (c_best['gru'][r] + o515_5[r] + c_best['unet'][r]) / 3.0 for r in nights_in_fold}
        c_rep_both = {
            r: (c_best['gru'][r] + 0.5 * o15_5[r] + 0.5 * o515_5[r] + c_best['unet'][r]) / 3.0
            for r in nights_in_fold
        }

        score_map = {
            'TCN_base_s04': tcn_base5,
            'C_pointwise': c_5seed,
            'C_infer_wake_mask': c_5seed,
            'TCN_onset15_s01': o15_2,
            'TCN_onset15_s04': o15_5,
            'C_replace_tcn_onset15_5seed_pointwise': c_rep_o15,
            'C_replace_tcn_onset15_5seed_infer_wake': c_rep_o15,
            'C_replace_tcn_onset15_5seed_exact_pr_infer_wake': c_rep_o15,
            'TCN_onset5_15_s04': o515_5,
            'C_replace_tcn_onset5_15_5seed_infer_wake': c_rep_o515,
            'C_replace_tcn_both_onset_5seed_infer_wake': c_rep_both,
            'C_replace_tcn_onset5_15_5seed_exact_pr_infer_wake': c_rep_o515,
        }

        for key in temp_diag:
            cs = np.concatenate([score_map[key][r] for r in cal_nights])
            t_opt, nll0, nll1 = fit_temperature(cy, cs)
            temp_diag[key].append(dict(fold=int(fold['fold']), T=t_opt, nll_before=nll0, nll_after=nll1))

        for name, grid_mode, infer_wake in VARIANT_SPECS:
            sbank = score_map[name]
            cs = np.concatenate([sbank[r] for r in cal_nights])
            if grid_mode == '201':
                thr, cal_f1 = calibrate_201(cy, cs)
            else:
                thr, cal_f1 = calibrate_exact_pr(cy, cs)

            fold_y, fold_p, fold_s = [], [], []
            for r in val_nights:
                yr = Y[r]
                sr = sbank[r]
                if infer_wake:
                    non_wake = (stages[r] != WAKE_IDX)
                    pr = ((sr >= thr) & non_wake).astype(np.int8)
                    sr_out = np.where(non_wake, sr, 0.0)
                else:
                    pr = (sr >= thr).astype(np.int8)
                    sr_out = sr
                fold_y.append(yr)
                fold_p.append(pr)
                fold_s.append(sr_out)
                rows_by_var[name].append(pd.DataFrame(dict(
                    record=np.full(len(yr), r, dtype=np.int32),
                    second=np.arange(len(yr), dtype=np.int32),
                    fold=np.full(len(yr), fold['fold'], dtype=np.int32),
                    target=yr.astype(np.int8),
                    score=sr_out.astype(np.float64),
                    prediction=pr.astype(np.int8),
                )))
            fy = np.concatenate(fold_y)
            fp = np.concatenate(fold_p)
            fs = np.concatenate(fold_s)
            fm = metrics(fy, fp, fs)
            fm.update(fold=int(fold['fold']), calibration_nights=cal_nights, validation_nights=val_nights,
                      threshold=float(thr), calibration_f1=float(cal_f1))
            folds_by_var[name].append(fm)

    OUT_PREDS.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, grid_mode, infer_wake in VARIANT_SPECS:
        df = pd.concat(rows_by_var[name], ignore_index=True)
        assert len(df) == 281520
        csv_path = OUT_PREDS / f'{proto}_{name}.csv.gz'
        df.to_csv(csv_path, index=False, compression='gzip')
        per_night = {}
        for r, g in df.groupby('record'):
            per_night[str(int(r))] = metrics(g['target'].values, g['prediction'].values, g['score'].values)
        results[name] = dict(
            grid_mode=grid_mode,
            infer_wake_mask=infer_wake,
            pooled=metrics(df['target'].values, df['prediction'].values, df['score'].values),
            folds=folds_by_var[name],
            per_night=per_night,
            events=event_diagnostics(df, stages),
            pred_file=str(csv_path.relative_to(ROOT)),
        )

    temp_summary = {
        k: dict(
            mean_T=float(np.mean([d['T'] for d in v])),
            min_T=float(np.min([d['T'] for d in v])),
            max_T=float(np.max([d['T'] for d in v])),
            folds=v,
        )
        for k, v in temp_diag.items()
    }

    return dict(protocol=proto, protocol_sha256=proto_sha, variants=results, temperature_diagnostics=temp_summary)


def main():
    t0 = time.time()
    Y = {r: load_y(r) for r in NIGHTS}
    stages = {r: load_stages(r) for r in NIGHTS}
    out = dict(
        generated_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        runtime_seconds=None,
        neural_cache_source=str(NEURAL_CACHE.relative_to(MAIN)),
        approach38_models_source=str(APPROACH38_MODELS.relative_to(MAIN)),
        versions=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            pandas=pd.__version__,
            scipy=scipy.__version__,
        ),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        protocols={},
    )
    for proto in ('v1', 'lono'):
        out['protocols'][proto] = evaluate_protocol(proto, Y, stages)

    v1_base = out['protocols']['v1']['variants']['C_infer_wake_mask']
    v1_prim = out['protocols']['v1']['variants']['C_replace_tcn_onset15_5seed_infer_wake']
    lo_base = out['protocols']['lono']['variants']['C_infer_wake_mask']
    lo_prim = out['protocols']['lono']['variants']['C_replace_tcn_onset15_5seed_infer_wake']

    lono_night_deltas = {
        str(r): lo_prim['per_night'][str(r)]['f1'] - lo_base['per_night'][str(r)]['f1']
        for r in NIGHTS
    }
    n_imp = sum(1 for d in lono_night_deltas.values() if d > 1e-12)
    n_tie = sum(1 for d in lono_night_deltas.values() if abs(d) <= 1e-12)
    n_reg = sum(1 for d in lono_night_deltas.values() if d < -1e-12)
    worst_night = min(lono_night_deltas.values())
    lono_delta = lo_prim['pooled']['f1'] - lo_base['pooled']['f1']
    v1_delta = v1_prim['pooled']['f1'] - v1_base['pooled']['f1']
    gate_pass = (lono_delta >= 0.005) and (v1_delta >= 0.010) and (n_imp >= 7) and (worst_night >= -0.015)

    out['primary_gate'] = dict(
        primary='C_replace_tcn_onset15_5seed_infer_wake',
        baseline='C_infer_wake_mask',
        v1_f1_delta=v1_delta,
        lono_f1_delta=lono_delta,
        lono_nights_improved=n_imp,
        lono_nights_tied=n_tie,
        lono_nights_regressed=n_reg,
        lono_worst_night_delta=worst_night,
        lono_night_deltas=lono_night_deltas,
        passed=bool(gate_pass),
    )
    out['runtime_seconds'] = round(time.time() - t0, 2)
    OUT_REPORT.mkdir(parents=True, exist_ok=True)
    (OUT_REPORT / 'summary.json').write_text(json.dumps(out, indent=2))

    print('\n=== Approach 39 Summary ===')
    for proto in ('v1', 'lono'):
        print(f'\nProtocol: {proto.upper()}')
        for name, _, _ in VARIANT_SPECS:
            v = out['protocols'][proto]['variants'][name]
            p = v['pooled']
            e = v['events']
            print(
                f"  {name:50s} | F1={p['f1']:.5f} P={p['precision']:.5f} R={p['recall']:.5f} "
                f"AP={p['average_precision']:.5f} | short_miss={e['short_missed']} "
                f"FA={e['false_alarm_runs']} ovFP={e['overlap_overpredicted_seconds']}"
            )
    print('\nTemperature diagnostics (LONO mean T):')
    for k, v in out['protocols']['lono']['temperature_diagnostics'].items():
        print(f"  {k:24s}: mean_T={v['mean_T']:.3f} [{v['min_T']:.3f}, {v['max_T']:.3f}]")
    print(
        f"\nPrimary gate passed: {gate_pass} "
        f"(LONO delta={lono_delta:+.5f}, V1 delta={v1_delta:+.5f}, nights {n_imp}/{n_tie}/{n_reg}, worst={worst_night:+.5f})"
    )


if __name__ == '__main__':
    main()
