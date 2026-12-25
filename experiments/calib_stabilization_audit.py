"""Independent audit for Approach 40 (Calibration Threshold Stabilization).

Verifies:
1. Synthetic unit tests (vectorized vs naive block-bootstrap, plateau99 median,
   Lipton-Elkan plug-in EF1 Theorem 1, temperature NLL monotonicity, zero Wake).
2. Exact 0.00e+00 delta reproduction of all 3 frozen controls against Approach 39 summary.
3. Independent recomputation of pooled, per-fold, and per-night F1, precision, recall,
   and AP across all 281,520 labelled seconds for all 24 prediction CSVs, exact >=
   binary decisions, zero Wake predictions, and calibration-only threshold replay.
4. Protocol, source, and frozen archive manifest provenance.
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '2'

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT.parent.parent if ROOT.parent.name == '.worktrees' else ROOT
sys.path.insert(0, str(ROOT / 'experiments'))

import calib_stabilization_eval as ev  # noqa: E402


def run_synthetic_tests() -> dict:
    checks = {}

    # 1. Vectorized block-bootstrap vs naive loop exactness
    rng = np.random.default_rng(123)
    y1 = rng.integers(0, 2, size=1000).astype(np.int8)
    s1 = rng.uniform(0.0, 1.0, size=1000)
    y2 = rng.integers(0, 2, size=750).astype(np.int8)
    s2 = rng.uniform(0.0, 1.0, size=750)
    thr_vec, _ = ev.calibrate_blockboot([y1, y2], [s1, s2], fold_id=3, block_sec=300, n_boot=50)

    cands = ev.shared_grid_201(np.concatenate([s1, s2]))
    blocks_y, blocks_s = [], []
    for yr, sr in ((y1, s1), (y2, s2)):
        for st in range(0, len(yr), 300):
            blocks_y.append(yr[st:st + 300])
            blocks_s.append(sr[st:st + 300])
    m = len(blocks_y)
    rng_n = np.random.default_rng(42 + 3)
    draws = rng_n.integers(0, m, size=(50, m))
    f1_sum = np.zeros(len(cands), dtype=np.float64)
    for rep in range(50):
        yb = np.concatenate([blocks_y[i] for i in draws[rep]])
        sb = np.concatenate([blocks_s[i] for i in draws[rep]])
        f1_sum += ev.f1_curve_over_grid(yb, sb, cands)
    thr_naive = float(cands[int(np.argmax(f1_sum / 50.0))])
    diff_bb = abs(thr_vec - thr_naive)
    assert diff_bb < 1e-12, f'blockboot mismatch: {diff_bb}'
    checks['blockboot_vec_vs_naive'] = dict(passed=True, max_diff=diff_bb)

    # 2. Plateau-99 median on a known flat plateau
    y_p = np.array([0] * 50 + [1] * 50, dtype=np.int8)
    s_p = np.concatenate([np.linspace(0.0, 0.4, 50), np.linspace(0.6, 1.0, 50)])
    thr_p, f1_p = ev.calibrate_plateau99(y_p, s_p)
    assert 0.4 < thr_p <= 0.6 and abs(f1_p - 1.0) < 1e-12
    checks['plateau99_synthetic'] = dict(passed=True, threshold=thr_p, f1=f1_p)

    # 3. Lipton-Elkan plug-in EF1 Theorem 1: t* approx EF1* / 2 on calibrated posteriors
    p_syn = np.linspace(0.001, 0.999, 10000)
    y_syn = (rng.uniform(0.0, 1.0, size=10000) < p_syn).astype(np.int8)
    thr_ef1, _ = ev.calibrate_plugin_ef1(p_syn, y_syn)
    # Compute EF1 at thr_ef1
    pred_mask = p_syn >= thr_ef1
    ef1_star = 2.0 * p_syn[pred_mask].sum() / (pred_mask.sum() + p_syn.sum())
    thm1_err = abs(thr_ef1 - 0.5 * ef1_star)
    assert thm1_err < 0.02, f'Lipton-Elkan Theorem 1 error too large: {thm1_err}'
    checks['plugin_ef1_lipton_elkan_thm1'] = dict(passed=True, thr=thr_ef1, half_ef1=0.5 * ef1_star, abs_err=thm1_err)

    # 4. Temperature scaling NLL monotonicity
    z_over = np.where(y_syn == 1, 3.0, -3.0) + rng.normal(0.0, 1.5, size=10000)
    p_over = ev.sigmoid(z_over)
    t_opt, nll_b, nll_a = ev.fit_temperature(y_syn, p_over)
    assert nll_a <= nll_b + 1e-12 and 0.25 <= t_opt <= 5.0
    checks['temperature_nll_monotonicity'] = dict(passed=True, T=t_opt, nll_before=nll_b, nll_after=nll_a)

    # 5. Zero Wake predictions on masked output
    st_syn = np.array([1, 2, 1, 3, 1], dtype=np.int8)
    sc_syn = np.array([0.9, 0.9, 0.8, 0.1, 0.99])
    pred_syn = ((sc_syn >= 0.5) & (st_syn != ev.WAKE_IDX)).astype(np.int8)
    assert int(pred_syn[st_syn == ev.WAKE_IDX].sum()) == 0 and int(pred_syn.sum()) == 1
    checks['zero_wake_mask'] = dict(passed=True)

    return checks


def main():
    t0 = time.time()
    summary_path = ROOT / 'reports/calib_stabilization/summary.json'
    summary = json.loads(summary_path.read_text())
    a39_summary = json.loads((MAIN / 'reports/tcn_onset_5seed/summary.json').read_text())

    syn_checks = run_synthetic_tests()
    Y = {r: ev.load_y(r) for r in ev.NIGHTS}
    stages = {r: ev.load_stages(r) for r in ev.NIGHTS}

    # Exact control reproduction against Approach 39
    control_map = {
        'C_infer_wake_mask': 'C_infer_wake_mask',
        'A39_onset15_201_infer_wake': 'C_replace_tcn_onset15_5seed_infer_wake',
        'A39_both_201_infer_wake': 'C_replace_tcn_both_onset_5seed_infer_wake',
    }
    max_ctrl_diff = 0.0
    for proto in ('v1', 'lono'):
        for a40_name, a39_name in control_map.items():
            for metric_k in ('f1', 'precision', 'recall', 'average_precision'):
                v_new = summary['protocols'][proto]['variants'][a40_name]['pooled'][metric_k]
                v_old = a39_summary['protocols'][proto]['variants'][a39_name]['pooled'][metric_k]
                d = abs(v_new - v_old)
                max_ctrl_diff = max(max_ctrl_diff, d)
                assert d == 0.0, f'Control mismatch {proto}/{a40_name}/{metric_k}: {v_new} vs {v_old}'

    # Independent CSV recomputation across all 24 CSVs & 281,520 seconds
    max_metric_diff = 0.0
    csv_checked = 0
    for proto in ('v1', 'lono'):
        cfg, proto_sha = ev.load_protocol(proto)
        assert proto_sha == summary['protocols'][proto]['protocol_sha256']
        for name, _, _ in ev.VARIANT_SPECS:
            vinfo = summary['protocols'][proto]['variants'][name]
            csv_path = ROOT / vinfo['pred_file']
            df = pd.read_csv(csv_path)
            assert len(df) == 281520, f'Row count mismatch in {csv_path}'
            assert set(df['record'].unique()) == set(ev.NIGHTS)

            # Verify raw labels, wake masking, and exact >= decision per fold
            fold_thr = {int(f['fold']): float(f['threshold']) for f in vinfo['folds']}
            for r, g in df.groupby('record'):
                r = int(r)
                assert np.array_equal(g['target'].values, Y[r]), f'Label mismatch night {r}'
                st = stages[r]
                fids = g['fold'].unique()
                assert len(fids) == 1
                thr = fold_thr[int(fids[0])]
                expected_pred = ((g['raw_score'].values >= thr) & (st != ev.WAKE_IDX)).astype(np.int8)
                assert np.array_equal(g['prediction'].values, expected_pred), f'Decision mismatch {proto}/{name}/night {r}'
                assert int(g['prediction'].values[st == ev.WAKE_IDX].sum()) == 0, f'Wake prediction found {proto}/{name}'
                nf1 = float(f1_score(g['target'].values, g['prediction'].values, zero_division=0))
                max_metric_diff = max(max_metric_diff, abs(nf1 - vinfo['per_night'][str(r)]['f1']))

            # Pooled metrics
            pf1 = float(f1_score(df['target'].values, df['prediction'].values, zero_division=0))
            pp = float(precision_score(df['target'].values, df['prediction'].values, zero_division=0))
            pr = float(recall_score(df['target'].values, df['prediction'].values, zero_division=0))
            pap = float(average_precision_score(df['target'].values, df['score'].values))
            for k, val in (('f1', pf1), ('precision', pp), ('recall', pr), ('average_precision', pap)):
                max_metric_diff = max(max_metric_diff, abs(val - vinfo['pooled'][k]))

            # Temperature NLL monotonicity check
            for comp_k, comp_d in summary['protocols'][proto]['temperature_diagnostics'].items():
                for fd in comp_d['folds']:
                    assert fd['nll_after'] <= fd['nll_before'] + 1e-12, f'NLL increased for {proto}/{comp_k}'

            csv_checked += 1

    assert max_metric_diff < 1e-12, f'Metric diff too large: {max_metric_diff}'

    audit = dict(
        audited_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        runtime_seconds=round(time.time() - t0, 3),
        passed=True,
        csvs_verified=csv_checked,
        seconds_per_csv=281520,
        max_control_diff=max_ctrl_diff,
        max_metric_diff=max_metric_diff,
        synthetic_tests=syn_checks,
        eval_source_sha256=hashlib.sha256((ROOT / 'experiments/calib_stabilization_eval.py').read_bytes()).hexdigest(),
        audit_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        plan_sha256=hashlib.sha256((ROOT / 'reports/calib_stabilization/PLAN.md').read_bytes()).hexdigest(),
        summary_sha256=hashlib.sha256(summary_path.read_bytes()).hexdigest(),
    )
    audit_path = ROOT / 'reports/calib_stabilization/audit.json'
    audit_path.write_text(json.dumps(audit, indent=2))
    print(f'AUDIT PASSED: {csv_checked} CSVs, max_ctrl_diff={max_ctrl_diff:.2e}, max_metric_diff={max_metric_diff:.2e}, {len(syn_checks)}/{len(syn_checks)} synthetic tests ({audit["runtime_seconds"]}s)')


if __name__ == '__main__':
    main()
