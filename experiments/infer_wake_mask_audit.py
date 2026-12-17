"""Independent audit for Approach 35: zero-recalibration inference-only Wake masking.

Usage:
  .venv/bin/python experiments/infer_wake_mask_audit.py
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
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

import infer_wake_mask as iwm

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT.parent.parent if ROOT.parent.name == '.worktrees' else ROOT
RAW = MAIN / 'beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data'
REPORT = ROOT / 'reports/infer_wake_mask'
ART = ROOT / 'artifacts/infer_wake_mask'

EXPECTED_C_V1 = 0.7277645816838216
EXPECTED_C_LONO = 0.7870305870432525


def run_synthetic_tests():
    # 1. Zero-recalibration: Wake scores cannot alter threshold vs pointwise.
    fold_syn = {'fold': 0, 'fit': [0], 'calibration': [1], 'validation': [2]}
    Y_syn = {
        0: np.array([0, 1, 0, 1], dtype=np.int8),
        1: np.array([0, 0, 0, 1, 1, 0], dtype=np.int8),
        2: np.array([0, 1, 0, 1], dtype=np.int8),
    }
    S_syn = {
        0: np.array([0.1, 0.9, 0.2, 0.8]),
        1: np.array([0.1, 0.6, 0.3, 0.7, 0.9, 0.2]),
        2: np.array([0.85, 0.85, 0.1, 0.8]),
    }
    p_pw = iwm.calibrate_candidate(fold_syn, S_syn, Y_syn, 'pointwise')
    p_iw = iwm.calibrate_candidate(fold_syn, S_syn, Y_syn, 'infer_wake_mask')
    p_ig = iwm.calibrate_candidate(fold_syn, S_syn, Y_syn, 'infer_wake_gap1')
    assert p_pw['threshold'] == p_iw['threshold'] == p_ig['threshold']

    # 2. Monotonic non-regression when Wake has 0 positives.
    st_val = np.array([1, 2, 2, 2], dtype=np.int8)  # index 0 is Wake with high score 0.85 and y=0
    pred_pw, _ = iwm.decode_night(S_syn[2], st_val, p_pw)
    pred_iw, _ = iwm.decode_night(S_syn[2], st_val, p_iw)
    assert pred_iw[st_val == 1].sum() == 0
    assert f1_score(Y_syn[2], pred_iw) >= f1_score(Y_syn[2], pred_pw)

    # 3. Plateau median selects midpoint of near-optimal thresholds.
    s_p = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.8, 0.9])
    y_p = np.array([0, 0, 0, 0, 0, 1, 1], dtype=np.int8)
    fold_p = {'fold': 0, 'fit': [0], 'calibration': [1], 'validation': [2]}
    p_plat = iwm.calibrate_candidate(fold_p, {1: s_p}, {1: y_p}, 'exact_pr_plateau_infer_wake')
    assert abs(p_plat['threshold'] - 0.8) < 1e-12

    # 4. Macro calibration averages individual night exact-PR thresholds.
    fold_m = {'fold': 0, 'fit': [0], 'calibration': [1, 2], 'validation': [3]}
    S_m = {1: np.array([0.1, 0.4, 0.8]), 2: np.array([0.1, 0.6, 0.9])}
    Y_m = {1: np.array([0, 1, 1], dtype=np.int8), 2: np.array([0, 1, 1], dtype=np.int8)}
    p_mac = iwm.calibrate_candidate(fold_m, S_m, Y_m, 'macro_cal_exact_pr_infer_wake')
    assert abs(p_mac['threshold'] - 0.5) < 1e-12, p_mac

    # 5. Zero held-out leakage across all 6 modes.
    for mode in (
        'pointwise', 'infer_wake_mask', 'exact_pr_infer_wake_mask',
        'infer_wake_gap1', 'exact_pr_plateau_infer_wake', 'macro_cal_exact_pr_infer_wake',
    ):
        p1 = iwm.calibrate_candidate(fold_syn, S_syn, Y_syn, mode)
        Y_syn2 = {**Y_syn, 2: np.array([1, 1, 1, 1], dtype=np.int8)}
        S_syn2 = {**S_syn, 2: np.array([0.99, 0.99, 0.99, 0.99])}
        p2 = iwm.calibrate_candidate(fold_syn, S_syn2, Y_syn2, mode)
        assert p1 == p2, (mode, p1, p2)

    return {
        'zero_recalibration_identical_threshold': 'PASS',
        'monotonic_wake_fp_removal': 'PASS',
        'plateau_median_check': 'PASS',
        'macro_cal_average_check': 'PASS',
        'zero_heldout_leakage': 'PASS',
    }


def main():
    t0 = time.time()
    summary = json.loads((REPORT / 'summary.json').read_text())
    raw_y = {r: np.load(RAW / f'target_{r}.npy').astype(np.int8) for r in range(10)}
    STG = {r: iwm.load_stages(r) for r in range(10)}

    syn = run_synthetic_tests()
    audit = {'synthetic_tests': syn, 'protocols': {}, 'status': 'PASS'}
    max_metric_diff = 0.0

    for proto in ('v1', 'lono'):
        cfg, proto_sha = iwm.load_protocol(proto)
        p_sum = summary['protocols'][proto]
        assert p_sum['protocol_sha256'] == proto_sha

        night_to_fold = {r: f['fold'] for f in cfg['folds'] for r in f['validation']}
        fold_scores = {}
        for fold in cfg['folds']:
            fid = fold['fold']
            fit_wake_pos = int(sum(raw_y[r][STG[r] == iwm.WAKE_IDX].sum() for r in fold['fit']))
            assert fit_wake_pos == 0, (proto, fid, fit_wake_pos)
            scores, epochs = iwm.load_candidate_c_scores(proto, fold, raw_y)
            assert epochs == p_sum['chosen_epochs'][str(fid)]
            fold_scores[fid] = scores

        # Verify identical calibration thresholds between C_pointwise and C_infer_wake_mask / C_infer_wake_gap1
        pw_params = p_sum['candidates']['C_pointwise']['fold_params']
        for same_thr_name in ('C_infer_wake_mask', 'C_infer_wake_gap1'):
            other_params = p_sum['candidates'][same_thr_name]['fold_params']
            for fid_s in pw_params:
                assert pw_params[fid_s]['threshold'] == other_params[fid_s]['threshold'], (proto, same_thr_name, fid_s)

        p_audit = {'candidates_verified': 0, 'control_reproduction_delta': None, 'identical_threshold_check': 'PASS'}
        for name, c_info in p_sum['candidates'].items():
            csv_path = ART / f'{proto}_{name}.csv'
            assert hashlib.sha256(csv_path.read_bytes()).hexdigest() == c_info['prediction_csv_sha256']
            df = pd.read_csv(csv_path)
            assert len(df) == 281520
            assert set(df['prediction'].unique()).issubset({0, 1})
            assert np.isfinite(df['score'].values).all()

            for r, g in df.groupby('record'):
                r = int(r)
                assert np.array_equal(g['second'].values, np.arange(len(raw_y[r])))
                assert np.array_equal(g['target'].values, raw_y[r])
                assert (g['fold'].values == night_to_fold[r]).all()
                if name != 'C_pointwise':
                    assert g['prediction'].values[STG[r] == iwm.WAKE_IDX].sum() == 0, (proto, name, r)

            mode = c_info['mode']
            for fold in cfg['folds']:
                fid = fold['fold']
                params = iwm.calibrate_candidate(fold, fold_scores[fid], raw_y, mode)
                saved = c_info['fold_params'][str(fid)]
                assert abs(params['threshold'] - saved['threshold']) == 0.0, (proto, name, fid)
                assert abs(params['cal_f1'] - saved['cal_f1']) < 1e-12
                for r in fold['validation']:
                    pred, _ = iwm.decode_night(fold_scores[fid][r], STG[r], params)
                    g = df[df['record'] == r]
                    assert np.array_equal(pred, g['prediction'].values.astype(np.int8)), (proto, name, r)

            y = df['target'].values
            p = df['prediction'].values
            s = df['score'].values
            re_f1 = float(f1_score(y, p, zero_division=0))
            re_pr = float(precision_score(y, p, zero_division=0))
            re_rc = float(recall_score(y, p, zero_division=0))
            re_ap = float(average_precision_score(y, s))
            for k, val in (('f1', re_f1), ('precision', re_pr), ('recall', re_rc), ('average_precision', re_ap)):
                diff = abs(val - c_info['pooled'][k])
                max_metric_diff = max(max_metric_diff, diff)
                assert diff < 1e-12, (proto, name, k, diff)

            if name == 'C_pointwise':
                exp = EXPECTED_C_V1 if proto == 'v1' else EXPECTED_C_LONO
                delta = abs(re_f1 - exp)
                assert delta < 1e-12, (proto, re_f1, exp)
                p_audit['control_reproduction_delta'] = delta
            p_audit['candidates_verified'] += 1

        audit['protocols'][proto] = p_audit

    audit['max_metric_diff'] = max_metric_diff
    audit['runtime_seconds'] = round(time.time() - t0, 3)
    (REPORT / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(f"AUDIT PASS (max_metric_diff={max_metric_diff:.2e}, runtime={audit['runtime_seconds']}s)")


if __name__ == '__main__':
    main()
