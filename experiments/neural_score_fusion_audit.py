"""Independent audit & synthetic unit tests for Approach 36 (neural score fusion).

Usage:
  .venv/bin/python experiments/neural_score_fusion_audit.py
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '2'

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT.parent.parent if ROOT.parent.name == '.worktrees' else ROOT
RAW = MAIN / 'beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data'
DATA = MAIN / 'reports/supervised/cache'
NEURAL_CACHE = MAIN / '.worktrees/fullnight-neural/reports/fullnight_neural/cache/followup/neural'
FINAL_CFGS = json.loads((MAIN / 'reports/fullnight_neural/final_configs.json').read_text())['chosen']
A35_SUMMARY = json.loads((MAIN / 'reports/infer_wake_mask/summary.json').read_text())
SUMMARY_PATH = ROOT / 'reports/neural_score_fusion/summary.json'
AUDIT_PATH = ROOT / 'reports/neural_score_fusion/audit.json'
NIGHTS = tuple(range(10))
WAKE_IDX = 1
EPS = 1e-6


def load_y(r):
    p = DATA / f'target_{r}.npy'
    return np.load(p if p.exists() else RAW / f'target_{r}.npy').astype(np.int8)


def load_stages(r):
    for p in (DATA / f'enriched_v1_{r}.npy', DATA / f'enriched_v1_{r}_0.npy'):
        if p.exists():
            return np.load(p)[:, 120:].argmax(1).astype(np.int8)
    raise FileNotFoundError(r)


def run_synthetic_tests():
    results = {}

    # 1. Temperature scaling strictly reduces or equals calibration NLL on overconfident logits
    rng = np.random.default_rng(123)
    z_true = rng.normal(-3.0, 1.5, size=5000)
    p_true = expit(z_true)
    y_syn = (rng.random(5000) < p_true).astype(np.int8)
    p_over = expit(z_true * 2.5)  # artificially overconfident by 2.5x
    z_over = np.log(np.clip(p_over, EPS, 1 - EPS) / (1 - np.clip(p_over, EPS, 1 - EPS)))
    nll_fn = lambda t: float(np.mean(np.logaddexp(0.0, z_over / t) - y_syn * (z_over / t)))
    t_hat = float(minimize_scalar(nll_fn, bounds=(0.25, 5.0), method='bounded', options={'xatol': 1e-8}).x)
    assert 2.0 < t_hat < 3.0 and nll_fn(t_hat) < nll_fn(1.0)
    results['temp_scaling_recovers_overconfidence'] = dict(passed=True, t_hat=round(t_hat, 4))

    # 2. Temperature scaling preserves exact per-model rank order (AP invariance)
    ap_before = float(average_precision_score(y_syn, p_over))
    ap_after = float(average_precision_score(y_syn, expit(z_over / t_hat)))
    assert abs(ap_before - ap_after) < 1e-12
    results['temp_scaling_preserves_single_model_ap'] = dict(passed=True, diff=abs(ap_before - ap_after))

    # 3. Logit mean vs probability mean: single near-zero veto behavior
    p1, p2, p3 = np.array([0.9, 0.9]), np.array([0.9, 0.9]), np.array([0.9, 0.01])
    pm = (p1 + p2 + p3) / 3.0
    lm = expit((np.log(p1 / (1 - p1)) + np.log(p2 / (1 - p2)) + np.log(p3 / (1 - p3))) / 3.0)
    assert abs(lm[0] - 0.9) < 1e-12 and lm[1] < pm[1]
    results['logit_mean_suppresses_disagreement'] = dict(passed=True, prob_mean=float(pm[1]), logit_mean=float(lm[1]))

    # 4. Reflect-padded 3s smoothing preserves constant signal and damps 1s isolated spike
    const = np.full(10, 0.42)
    k3 = np.array([0.25, 0.50, 0.25])
    sm_const = np.convolve(np.pad(const, 1, mode='reflect'), k3, mode='valid')
    assert np.max(np.abs(sm_const - const)) < 1e-12
    spike = np.zeros(11)
    spike[5] = 1.0
    sm_spike = np.convolve(np.pad(spike, 1, mode='reflect'), k3, mode='valid')
    assert abs(sm_spike[5] - 0.50) < 1e-12 and abs(sm_spike.sum() - 1.0) < 1e-12
    results['smooth3_constant_and_spike_damping'] = dict(passed=True, peak_after=float(sm_spike[5]))

    # 5. Zero-recalibration Wake mask leaves calibration threshold identical and zeros Wake predictions
    s_syn = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    st_syn = np.array([WAKE_IDX, 2, 2, WAKE_IDX, 2])
    pred_unmasked = (s_syn >= 0.7).astype(np.int8)
    pred_masked = ((s_syn >= 0.7) & (st_syn != WAKE_IDX)).astype(np.int8)
    assert pred_unmasked.tolist() == [1, 1, 1, 0, 0] and pred_masked.tolist() == [0, 1, 1, 0, 0]
    results['infer_wake_mask_zeros_wake_only'] = dict(passed=True)

    return results


def main():
    t0 = time.time()
    summary = json.loads(SUMMARY_PATH.read_text())
    Y = {r: load_y(r) for r in NIGHTS}
    STG = {r: load_stages(r) for r in NIGHTS}

    max_metric_diff = 0.0
    control_diffs = {}
    csv_checks = {}

    for proto in ('v1', 'lono'):
        cfg_path = ROOT / summary['protocols'][proto]['config']
        cfg = json.loads(cfg_path.read_text())
        assert hashlib.sha256(cfg_path.read_bytes()).hexdigest() == summary['protocols'][proto]['protocol_sha256']

        # Exact reproduction of Approach 35 controls
        for ctrl in ('C_pointwise', 'C_infer_wake_mask'):
            a36_f1 = summary['protocols'][proto]['candidates'][ctrl]['pooled']['f1']
            a35_f1 = A35_SUMMARY['protocols'][proto]['candidates'][ctrl]['pooled']['f1']
            diff = abs(a36_f1 - a35_f1)
            control_diffs[f'{proto}_{ctrl}'] = diff
            assert diff == 0.0, f'Control mismatch for {proto} {ctrl}: {diff}'

        # Exact threshold identity between C_pointwise and C_infer_wake_mask
        for f_str in summary['protocols'][proto]['candidates']['C_pointwise']['calibration']:
            t_pw = summary['protocols'][proto]['candidates']['C_pointwise']['calibration'][f_str]['threshold']
            t_wm = summary['protocols'][proto]['candidates']['C_infer_wake_mask']['calibration'][f_str]['threshold']
            assert t_pw == t_wm

        # Verify every CSV independently
        val_fold_map = {}
        for fold in cfg['folds']:
            for r in fold['validation']:
                val_fold_map[int(r)] = int(fold['fold'])

        for name, cinfo in summary['protocols'][proto]['candidates'].items():
            csv_path = ROOT / cinfo['prediction_csv']
            assert hashlib.sha256(csv_path.read_bytes()).hexdigest() == cinfo['prediction_sha256']
            df = pd.read_csv(csv_path)
            assert len(df) == 281520
            assert list(df.columns) == ['record', 'fold', 'second', 'target', 'score', 'raw_score', 'prediction']
            assert np.isfinite(df['score'].values).all() and np.isfinite(df['raw_score'].values).all()
            assert set(np.unique(df['prediction'].values)).issubset({0, 1})

            for r, g in df.groupby('record'):
                r = int(r)
                assert np.array_equal(g['target'].values, Y[r])
                assert (g['fold'].values == val_fold_map[r]).all()
                f_str = str(val_fold_map[r])
                cal = cinfo['calibration'][f_str]
                thr = cal['threshold']
                if cal['wake_mask']:
                    expected_pred = ((g['raw_score'].values >= thr) & (STG[r] != WAKE_IDX)).astype(np.int8)
                    assert int(g['prediction'].values[STG[r] == WAKE_IDX].sum()) == 0
                else:
                    expected_pred = (g['raw_score'].values >= thr).astype(np.int8)
                assert np.array_equal(g['prediction'].values.astype(np.int8), expected_pred)

            # Recompute pooled metrics
            p_f1 = float(f1_score(df['target'].values, df['prediction'].values, zero_division=0))
            p_pr = float(precision_score(df['target'].values, df['prediction'].values, zero_division=0))
            p_rc = float(recall_score(df['target'].values, df['prediction'].values, zero_division=0))
            p_ap = float(average_precision_score(df['target'].values, df['score'].values))
            for k, v in (('f1', p_f1), ('precision', p_pr), ('recall', p_rc), ('average_precision', p_ap)):
                d = abs(v - cinfo['pooled'][k])
                max_metric_diff = max(max_metric_diff, d)
                assert d < 1e-12, f'{proto} {name} {k} diff={d}'

            # Check temperature calibration strictly reduced/maintained NLL on calibration nights
            if 'temperatures' in cinfo['calibration']['0']:
                for f_str, cal in cinfo['calibration'].items():
                    for m, tm in cal['temperatures'].items():
                        assert 0.25 <= tm <= 5.0
                        assert cal['nll_after'][m] <= cal['nll_before'][m] + 1e-12

            csv_checks[f'{proto}_{name}'] = 'passed'

    syn = run_synthetic_tests()
    audit = {
        'status': 'passed',
        'runtime_seconds': round(time.time() - t0, 3),
        'checked_csvs': len(csv_checks),
        'max_metric_diff': max_metric_diff,
        'control_diffs_vs_approach35': control_diffs,
        'synthetic_tests': syn,
        'csv_checks': csv_checks,
    }
    AUDIT_PATH.write_text(json.dumps(audit, indent=2) + '\n')
    print(f"AUDIT PASSED ({len(csv_checks)} CSVs, max_metric_diff={max_metric_diff:.2e}, 5/5 synthetic tests) in {audit['runtime_seconds']} s")


if __name__ == '__main__':
    main()
