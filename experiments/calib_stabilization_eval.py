"""Evaluate Approach 40: Calibration Threshold Stabilization & Temperature-Calibrated Fusion.

Evaluates 12 preregistered calibration-only variants (3 frozen controls + 5 Base A
onset15 variants + 4 Base B both_onset variants) across all 281,520 labelled seconds
under V1 (configs/cv.json) and LONO (configs/lono_v1.json). Zero model retraining,
strictly 2 CPU threads.

Usage:
  .venv/bin/python experiments/calib_stabilization_eval.py
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '2'

import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
MAIN = Path(subprocess.check_output(['git', 'rev-parse', '--path-format=absolute', '--git-common-dir'], cwd=ROOT, text=True).strip()).parent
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

APPROACH39_MODELS = resolve_path([
    MAIN / '.git/worktree-archive/experiment--2026-12-24-tcn-onset-5seed/artifacts/tcn_onset_5seed/models',
    MAIN / '.worktrees/tcn-onset-5seed/artifacts/tcn_onset_5seed/models',
], 'Archived Approach 39 s2..s4 & onset5_15 models')

FINAL_CFGS = json.loads((MAIN / 'reports/fullnight_neural/final_configs.json').read_text())['chosen']
OUT_REPORT = ROOT / 'reports/calib_stabilization'
OUT_PREDS = ROOT / 'artifacts/calib_stabilization/preds'

NIGHTS = tuple(range(10))
STAGES = ('-1', '0', '1', '2', '3', '4')
WAKE_IDX = 1
EPS = 1e-6
TEMP_BOUNDS = (0.25, 5.0)
FIXED_EPOCH = 32
BLOCK_SEC = 300
N_BOOT = 200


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


def sigmoid(z: np.ndarray) -> np.ndarray:
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


def fit_temperature(y: np.ndarray, p: np.ndarray):
    z = safe_logit(p)
    yf = y.astype(np.float64)

    def nll(t):
        zt = z / t
        return float(np.mean(np.logaddexp(0.0, zt) - yf * zt))

    res = minimize_scalar(nll, bounds=TEMP_BOUNDS, method='bounded', options={'xatol': 1e-8})
    t_opt = float(res.x)
    return t_opt, float(nll(1.0)), float(nll(t_opt))


def apply_temperature(p: np.ndarray, t: float) -> np.ndarray:
    return sigmoid(safe_logit(p) / t)


def f1_curve_over_grid(y: np.ndarray, score: np.ndarray, cands: np.ndarray) -> np.ndarray:
    order = np.argsort(score, kind='stable')
    s = score[order]
    cpos = np.concatenate([[0], np.cumsum(y[order])])
    first = np.searchsorted(s, cands, side='left')
    pp = len(s) - first
    tp = cpos[-1] - cpos[first]
    denom = pp + cpos[-1]
    return np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1), 0.0)


def shared_grid_201(score: np.ndarray) -> np.ndarray:
    return np.unique(np.quantile(score, np.linspace(0.0, 1.0, 201)))


def calibrate_raw201(y: np.ndarray, score: np.ndarray):
    cands = shared_grid_201(score)
    f = f1_curve_over_grid(y, score, cands)
    idx = int(np.argmax(f))
    return float(cands[idx]), float(f[idx])


def calibrate_plateau99(y: np.ndarray, score: np.ndarray):
    cands = shared_grid_201(score)
    f = f1_curve_over_grid(y, score, cands)
    f_max = float(f.max())
    plateau = cands[f >= 0.99 * f_max]
    thr = float(np.median(plateau))
    cal_f1 = float(f1_score(y, (score >= thr).astype(np.int8), zero_division=0))
    return thr, cal_f1


def calibrate_blockboot(cal_y_list, cal_score_list, fold_id: int, block_sec: int = BLOCK_SEC, n_boot: int = N_BOOT):
    cs_all = np.concatenate(cal_score_list)
    cy_all = np.concatenate(cal_y_list)
    cands = shared_grid_201(cs_all)
    n_grid = len(cands)

    blocks_y, blocks_s = [], []
    for yr, sr in zip(cal_y_list, cal_score_list):
        for start in range(0, len(yr), block_sec):
            blocks_y.append(yr[start:start + block_sec])
            blocks_s.append(sr[start:start + block_sec])

    m = len(blocks_y)
    tp_mat = np.empty((m, n_grid), dtype=np.float64)
    pp_mat = np.empty((m, n_grid), dtype=np.float64)
    pos_vec = np.empty(m, dtype=np.float64)
    for b, (yb, sb) in enumerate(zip(blocks_y, blocks_s)):
        pos_vec[b] = float(yb.sum())
        order = np.argsort(sb, kind='stable')
        s_ord = sb[order]
        cpos = np.concatenate([[0], np.cumsum(yb[order])])
        first = np.searchsorted(s_ord, cands, side='left')
        pp_mat[b] = len(s_ord) - first
        tp_mat[b] = cpos[-1] - cpos[first]

    rng = np.random.default_rng(42 + int(fold_id))
    draws = rng.integers(0, m, size=(n_boot, m))
    counts = np.zeros((n_boot, m), dtype=np.float64)
    for rep in range(n_boot):
        counts[rep] = np.bincount(draws[rep], minlength=m)

    tp_boot = counts @ tp_mat
    pp_boot = counts @ pp_mat
    pos_boot = (counts @ pos_vec)[:, None]
    denom = pp_boot + pos_boot
    f1_boot = np.where(denom > 0.0, 2.0 * tp_boot / np.maximum(denom, 1.0), 0.0)
    mean_f1 = f1_boot.mean(axis=0)
    idx = int(np.argmax(mean_f1))
    thr = float(cands[idx])
    cal_f1 = float(f1_score(cy_all, (cs_all >= thr).astype(np.int8), zero_division=0))
    return thr, cal_f1


def calibrate_plugin_ef1(score: np.ndarray, y_cal: np.ndarray):
    cands = shared_grid_201(score)
    order = np.argsort(score, kind='stable')
    s = score[order]
    cprob = np.concatenate([[0.0], np.cumsum(s)])
    first = np.searchsorted(s, cands, side='left')
    pp = len(s) - first
    etp = cprob[-1] - cprob[first]
    epos = cprob[-1]
    denom = pp + epos
    ef1 = np.where(denom > 0.0, 2.0 * etp / np.maximum(denom, 1e-15), 0.0)
    idx = int(np.argmax(ef1))
    thr = float(cands[idx])
    cal_f1 = float(f1_score(y_cal, (score >= thr).astype(np.int8), zero_division=0))
    return thr, cal_f1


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
    fold_tag = f"{proto}_fold{fold['fold']}"
    fold_dir_c = NEURAL_CACHE / fold_tag
    fold_dir_a38 = APPROACH38_MODELS / fold_tag
    fold_dir_a39 = APPROACH39_MODELS / fold_tag
    cal_nights = fold['calibration']
    cy = np.concatenate([Y[r] for r in cal_nights])

    c_best_parts = {}
    for fam, cfg in FINAL_CFGS.items():
        arrs5 = [np.load(fold_dir_c / f'{cfg}_s{s}.npz') for s in range(5)]
        bank = {}
        for k in arrs5[0].files:
            e, r = map(int, k[1:].split('_'))
            bank.setdefault(e, {})[r] = np.mean([a[k] for a in arrs5], axis=0).astype(np.float64)
        best_e, best_cf = None, -1.0
        for e in sorted(bank):
            cs = np.concatenate([bank[e][r] for r in cal_nights])
            _, cf = calibrate_raw201(cy, cs)
            if cf > best_cf:
                best_cf, best_e = cf, e
        c_best_parts[fam] = bank[best_e]

    a38_s01 = [np.load(fold_dir_a38 / f'tcn_onset15_rankgauss_L256_bcepwsqrt_d0.1_s{s}.npz') for s in (0, 1)]
    a39_s24 = [np.load(fold_dir_a39 / f'tcn_onset15_rankgauss_L256_bcepwsqrt_d0.1_s{s}.npz') for s in (2, 3, 4)]
    onset15_all5 = a38_s01 + a39_s24
    onset5_15_all5 = [np.load(fold_dir_a39 / f'tcn_onset5_15_rankgauss_L256_bcepwsqrt_d0.1_s{s}.npz') for s in range(5)]
    nights_in_fold = sorted({int(k.split('_')[1]) for k in a38_s01[0].files if k.startswith(f'e{FIXED_EPOCH}_')})

    tcn_onset15 = {
        r: np.mean([a[f'e{FIXED_EPOCH}_{r}'] for a in onset15_all5], axis=0).astype(np.float64)
        for r in nights_in_fold
    }
    tcn_onset5_15 = {
        r: np.mean([a[f'e{FIXED_EPOCH}_{r}'] for a in onset5_15_all5], axis=0).astype(np.float64)
        for r in nights_in_fold
    }
    return c_best_parts, tcn_onset15, tcn_onset5_15


# (name, score_key, cal_mode)
VARIANT_SPECS = [
    ('C_infer_wake_mask', 'C_base', 'raw201'),
    ('A39_onset15_201_infer_wake', 'onset15', 'raw201'),
    ('A39_both_201_infer_wake', 'both', 'raw201'),
    ('A40_onset15_blockboot_infer_wake', 'onset15', 'blockboot'),
    ('A40_onset15_plateau99_infer_wake', 'onset15', 'plateau99'),
    ('A40_onset15_temp_201_infer_wake', 'onset15_temp', 'raw201'),
    ('A40_onset15_temp_plugin_infer_wake', 'onset15_temp', 'plugin_ef1'),
    ('A40_onset15_temp_blockboot_infer_wake', 'onset15_temp', 'blockboot'),
    ('A40_both_blockboot_infer_wake', 'both', 'blockboot'),
    ('A40_both_plateau99_infer_wake', 'both', 'plateau99'),
    ('A40_both_temp_plugin_infer_wake', 'both_temp', 'plugin_ef1'),
    ('A40_both_temp_blockboot_infer_wake', 'both_temp', 'blockboot'),
]


def evaluate_protocol(proto: str, Y: dict, stages: dict) -> dict:
    cfg, proto_sha = load_protocol(proto)
    rows_by_var = {name: [] for name, _, _ in VARIANT_SPECS}
    folds_by_var = {name: [] for name, _, _ in VARIANT_SPECS}
    temp_diag = {k: [] for k in ('gru_c', 'tcn_onset15', 'tcn_onset5_15', 'unet_c')}

    for fold in cfg['folds']:
        cal_nights = fold['calibration']
        val_nights = fold['validation']
        fold_id = int(fold['fold'])
        cy = np.concatenate([Y[r] for r in cal_nights])
        cy_list = [Y[r] for r in cal_nights]

        c_parts, tcn_o15, tcn_o515 = load_fold_banks(proto, fold, Y)
        all_r = sorted(set(cal_nights) | set(val_nights))

        # Fit calibration-only per-architecture NLL temperatures
        comp_map = {
            'gru_c': c_parts['gru'],
            'tcn_onset15': tcn_o15,
            'tcn_onset5_15': tcn_o515,
            'unet_c': c_parts['unet'],
        }
        temps = {}
        cal_parts = {}
        for k, bank in comp_map.items():
            t_opt, nll_b, nll_a = fit_temperature(cy, np.concatenate([bank[r] for r in cal_nights]))
            temps[k] = t_opt
            temp_diag[k].append(dict(fold=fold_id, T=t_opt, nll_before=nll_b, nll_after=nll_a))
            cal_parts[k] = {r: apply_temperature(bank[r], t_opt) for r in all_r}

        score_banks = {
            'C_base': {r: (c_parts['gru'][r] + c_parts['tcn'][r] + c_parts['unet'][r]) / 3.0 for r in all_r},
            'onset15': {r: (c_parts['gru'][r] + tcn_o15[r] + c_parts['unet'][r]) / 3.0 for r in all_r},
            'both': {r: (c_parts['gru'][r] + 0.5 * tcn_o15[r] + 0.5 * tcn_o515[r] + c_parts['unet'][r]) / 3.0 for r in all_r},
            'onset15_temp': {r: (cal_parts['gru_c'][r] + cal_parts['tcn_onset15'][r] + cal_parts['unet_c'][r]) / 3.0 for r in all_r},
            'both_temp': {r: (cal_parts['gru_c'][r] + 0.5 * cal_parts['tcn_onset15'][r] + 0.5 * cal_parts['tcn_onset5_15'][r] + cal_parts['unet_c'][r]) / 3.0 for r in all_r},
        }

        for name, skey, cal_mode in VARIANT_SPECS:
            bank = score_banks[skey]
            cs_list = [bank[r] for r in cal_nights]
            cs = np.concatenate(cs_list)
            if cal_mode == 'raw201':
                thr, cal_f1 = calibrate_raw201(cy, cs)
            elif cal_mode == 'blockboot':
                thr, cal_f1 = calibrate_blockboot(cy_list, cs_list, fold_id=fold_id)
            elif cal_mode == 'plateau99':
                thr, cal_f1 = calibrate_plateau99(cy, cs)
            elif cal_mode == 'plugin_ef1':
                thr, cal_f1 = calibrate_plugin_ef1(cs, cy)
            else:
                raise ValueError(cal_mode)

            vy_list, vp_list, vs_list = [], [], []
            for r in val_nights:
                sc = bank[r]
                st = stages[r]
                pred = ((sc >= thr) & (st != WAKE_IDX)).astype(np.int8)
                score_out = np.where(st != WAKE_IDX, sc, 0.0)
                vy_list.append(Y[r])
                vp_list.append(pred)
                vs_list.append(score_out)
                rows_by_var[name].append(pd.DataFrame({
                    'record': np.full(len(sc), r, dtype=np.int16),
                    'second': np.arange(len(sc), dtype=np.int32),
                    'fold': np.full(len(sc), fold_id, dtype=np.int8),
                    'target': Y[r],
                    'score': score_out.astype(np.float64),
                    'raw_score': sc.astype(np.float64),
                    'prediction': pred,
                }))
            fm = metrics(np.concatenate(vy_list), np.concatenate(vp_list), np.concatenate(vs_list))
            fm.update(fold=fold_id, calibration_nights=cal_nights, validation_nights=val_nights, threshold=thr, calibration_f1=cal_f1)
            folds_by_var[name].append(fm)

    OUT_PREDS.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, skey, cal_mode in VARIANT_SPECS:
        df = pd.concat(rows_by_var[name], ignore_index=True)
        assert len(df) == 281520
        csv_path = OUT_PREDS / f'{proto}_{name}.csv.gz'
        df.to_csv(csv_path, index=False, compression='gzip')
        per_night = {
            str(int(r)): metrics(g['target'].values, g['prediction'].values, g['score'].values)
            for r, g in df.groupby('record')
        }
        results[name] = dict(
            score_key=skey,
            cal_mode=cal_mode,
            infer_wake_mask=True,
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
        settings=dict(block_sec=BLOCK_SEC, n_boot=N_BOOT, temp_bounds=list(TEMP_BOUNDS), eps=EPS, fixed_epoch=FIXED_EPOCH),
        sources=dict(
            neural_cache=str(NEURAL_CACHE.relative_to(MAIN)),
            approach38_models=str(APPROACH38_MODELS.relative_to(MAIN)),
            approach39_models=str(APPROACH39_MODELS.relative_to(MAIN)),
        ),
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
    v1_prim = out['protocols']['v1']['variants']['A40_onset15_blockboot_infer_wake']
    lo_base = out['protocols']['lono']['variants']['C_infer_wake_mask']
    lo_prim = out['protocols']['lono']['variants']['A40_onset15_blockboot_infer_wake']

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
        primary='A40_onset15_blockboot_infer_wake',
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

    print('\n=== Approach 40 Summary ===')
    for proto in ('v1', 'lono'):
        print(f'\nProtocol: {proto.upper()}')
        for name, _, _ in VARIANT_SPECS:
            v = out['protocols'][proto]['variants'][name]
            p = v['pooled']
            e = v['events']
            deltas = [v['per_night'][str(r)]['f1'] - out['protocols'][proto]['variants']['C_infer_wake_mask']['per_night'][str(r)]['f1'] for r in NIGHTS]
            n_up = sum(1 for d in deltas if d > 1e-12)
            w_min = min(deltas)
            print(
                f"  {name:42s} | F1={p['f1']:.5f} P={p['precision']:.5f} R={p['recall']:.5f} "
                f"AP={p['average_precision']:.5f} | up={n_up:2d}/10 worst={w_min:+.5f} | "
                f"short={e['short_missed']} FA={e['false_alarm_runs']:3d} ovFP={e['overlap_overpredicted_seconds']:4d}"
            )
    print(
        f"\nPrimary gate passed: {gate_pass} "
        f"(LONO delta={lono_delta:+.5f}, V1 delta={v1_delta:+.5f}, nights {n_imp}/{n_tie}/{n_reg}, worst={worst_night:+.5f})"
    )
    print(f"Runtime: {out['runtime_seconds']} s")


if __name__ == '__main__':
    main()
