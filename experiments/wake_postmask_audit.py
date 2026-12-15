"""Independent audit for Approach 34: post-threshold Wake gating and calibration grids.

Usage:
  .venv/bin/python experiments/wake_postmask_audit.py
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

import wake_postmask as wp

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT.parent.parent if ROOT.parent.name == '.worktrees' else ROOT
RAW = MAIN / 'beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data'
REPORT = ROOT / 'reports/wake_postmask'
ART = ROOT / 'artifacts/wake_postmask'

EXPECTED_C_V1 = 0.7277645816838216
EXPECTED_C_LONO = 0.7870305870432525
EXPECTED_A33_WAKE_V1 = 0.7344880217665406
EXPECTED_A33_WAKE_LONO = 0.7807725748354242


def run_synthetic_tests():
    # 1. Post-threshold Wake mask preserves unmasked 201-quantile grid while excluding Wake seconds.
    rng = np.random.default_rng(42)
    scores = rng.uniform(0.0, 1.0, size=1000)
    stages = np.full(1000, 2, dtype=np.int8)
    stages[:300] = 1  # 30% Wake
    y = np.zeros(1000, dtype=np.int8)
    y[scores > 0.85] = 1
    y[stages == 1] = 0
    unmasked_grid = np.unique(np.quantile(scores, np.linspace(0.0, 1.0, 201)))
    pre_grid = np.unique(np.quantile(np.where(stages == 1, 0.0, scores), np.linspace(0.0, 1.0, 201)))
    assert len(unmasked_grid) == 201 and len(pre_grid) < 150, (len(unmasked_grid), len(pre_grid))
    eff = np.where(stages != 1, scores, -1.0)
    thr, _, n_grid = wp.maximize_f1_over_grid(y, eff, unmasked_grid)
    assert n_grid == 201
    pred = ((scores >= thr) & (stages != 1)).astype(np.int8)
    assert pred[stages == 1].sum() == 0

    # 2. Non-Wake quantile grid excludes Wake scores.
    scores_nw = scores.copy()
    scores_nw[stages == 1] = 0.999999  # Extreme Wake artifact
    nw_grid = np.unique(np.quantile(scores_nw[stages != 1], np.linspace(0.0, 1.0, 201)))
    assert nw_grid[-1] < 0.999999

    # 3. Exact PR threshold matches brute-force max F1 with first-max tie-break.
    s_small = np.array([0.1, 0.2, 0.2, 0.5, 0.8, 0.9])
    y_small = np.array([0, 0, 1, 0, 1, 1], dtype=np.int8)
    cands = np.unique(s_small)
    thr_fast, f_fast, _ = wp.maximize_f1_over_grid(y_small, s_small, cands)
    best_bf = (-1.0, cands[0])
    for t in cands:
        f1 = float(f1_score(y_small, (s_small >= t).astype(np.int8), zero_division=0))
        if f1 > best_bf[0]:
            best_bf = (f1, float(t))
    assert abs(thr_fast - best_bf[1]) == 0.0 and abs(f_fast - best_bf[0]) < 1e-12

    # 4. Non-Wake gap-1 closure bridges non-Wake 1-0-1 but NEVER bridges a Wake second.
    s_g = np.array([0.9, 0.1, 0.9, 0.9, 0.1, 0.9])
    st_g = np.array([2, 2, 2, 2, 1, 2], dtype=np.int8)
    out_g = wp.decode_post_wake_gap1(s_g, st_g, 0.5)
    assert np.array_equal(out_g, np.array([1, 1, 1, 1, 0, 1], dtype=np.int8)), out_g

    # 5. Zero held-out leakage: altering validation scores/labels cannot change calibration params.
    fold_syn = {'fold': 0, 'fit': [0], 'calibration': [1], 'validation': [2]}
    Y_syn = {0: np.array([0, 1, 0, 1], dtype=np.int8), 1: np.array([0, 0, 1, 1], dtype=np.int8), 2: np.array([0, 0, 0, 0], dtype=np.int8)}
    S_syn = {0: np.array([0.1, 0.9, 0.2, 0.8]), 1: np.array([0.1, 0.2, 0.7, 0.9]), 2: np.array([0.1, 0.1, 0.1, 0.1])}
    ST_syn = {0: np.array([1, 2, 2, 2], dtype=np.int8), 1: np.array([1, 2, 2, 2], dtype=np.int8), 2: np.array([2, 2, 2, 2], dtype=np.int8)}
    for mode in ('pointwise', 'pre_wake_mask', 'post_wake_mask', 'nonwake_grid_wake_mask', 'exact_pr_pointwise', 'exact_pr_wake_mask', 'post_wake_gap1'):
        p1 = wp.calibrate_candidate(fold_syn, S_syn, Y_syn, ST_syn, mode)
        Y_syn2 = {**Y_syn, 2: np.array([1, 1, 1, 1], dtype=np.int8)}
        S_syn2 = {**S_syn, 2: np.array([0.99, 0.99, 0.99, 0.99])}
        p2 = wp.calibrate_candidate(fold_syn, S_syn2, Y_syn2, ST_syn, mode)
        assert p1 == p2, (mode, p1, p2)

    return {
        'post_wake_grid_preservation': 'PASS',
        'nonwake_grid_exclusion': 'PASS',
        'exact_pr_bruteforce_match': 'PASS',
        'post_wake_gap1_no_wake_bridge': 'PASS',
        'zero_heldout_leakage': 'PASS',
    }


def main():
    t0 = time.time()
    summary = json.loads((REPORT / 'summary.json').read_text())
    raw_y = {r: np.load(RAW / f'target_{r}.npy').astype(np.int8) for r in range(10)}
    STG = {r: wp.load_stages(r) for r in range(10)}

    syn = run_synthetic_tests()
    audit = {'synthetic_tests': syn, 'protocols': {}, 'status': 'PASS'}
    max_metric_diff = 0.0

    for proto in ('v1', 'lono'):
        cfg, proto_sha = wp.load_protocol(proto)
        p_sum = summary['protocols'][proto]
        assert p_sum['protocol_sha256'] == proto_sha

        night_to_fold = {r: f['fold'] for f in cfg['folds'] for r in f['validation']}
        fold_scores = {}
        for fold in cfg['folds']:
            fid = fold['fold']
            fit_wake_pos = int(sum(raw_y[r][STG[r] == wp.WAKE_IDX].sum() for r in fold['fit']))
            assert fit_wake_pos == 0, (proto, fid, fit_wake_pos)
            scores, epochs = wp.load_candidate_c_scores(proto, fold, raw_y)
            assert epochs == p_sum['chosen_epochs'][str(fid)]
            fold_scores[fid] = scores

        p_audit = {'candidates_verified': 0, 'control_reproduction_delta': None, 'a33_wake_reproduction_delta': None}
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
                if name != 'C_pointwise' and name != 'C_exact_pr_pointwise':
                    # Wake-masked candidates must predict 0 on all Wake seconds.
                    assert g['prediction'].values[STG[r] == wp.WAKE_IDX].sum() == 0, (proto, name, r)

            mode = c_info['mode']
            for fold in cfg['folds']:
                fid = fold['fold']
                params = wp.calibrate_candidate(fold, fold_scores[fid], raw_y, STG, mode)
                saved = c_info['fold_params'][str(fid)]
                assert abs(params['threshold'] - saved['threshold']) == 0.0, (proto, name, fid)
                assert abs(params['cal_f1'] - saved['cal_f1']) < 1e-12
                for r in fold['validation']:
                    pred, _ = wp.decode_night(fold_scores[fid][r], STG[r], params)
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
            if name == 'C_pre_wake_mask':
                exp = EXPECTED_A33_WAKE_V1 if proto == 'v1' else EXPECTED_A33_WAKE_LONO
                delta = abs(re_f1 - exp)
                assert delta < 1e-12, (proto, re_f1, exp)
                p_audit['a33_wake_reproduction_delta'] = delta
            p_audit['candidates_verified'] += 1

        audit['protocols'][proto] = p_audit

    audit['max_metric_diff'] = max_metric_diff
    audit['runtime_seconds'] = round(time.time() - t0, 3)
    (REPORT / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(f"AUDIT PASS (max_metric_diff={max_metric_diff:.2e}, runtime={audit['runtime_seconds']}s)")


if __name__ == '__main__':
    main()
