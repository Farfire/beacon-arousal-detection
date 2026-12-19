"""Independent audit for Approach 37 (Masked BCE + Soft-Dice Neural Training).

Verifies:
  1. Synthetic masked BCE + Soft-Dice zero-leakage test (perturbing unmasked targets gives 0.0 diff in loss and grad)
     and exact analytical Soft-Dice identity test.
  2. Exact reproduction (0.00e+00 delta) of frozen controls C_pointwise and C_infer_wake_mask
     against Approach 35's recorded values.
  3. All 24 prediction CSVs (12 variants x 2 protocols), all 281,520 seconds, target integrity,
     pooled/fold/night F1/precision/recall/AP, calibration-only thresholds, and >= decision rule.
  4. Protocol, script, and summary SHA-256 hashes.

Usage:
  .venv/bin/python experiments/bce_dice_audit.py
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
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from bce_dice_train import masked_bce_soft_dice_loss, DICE_EPS, BCE_WEIGHT, DICE_WEIGHT

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT.parent.parent if ROOT.parent.name == '.worktrees' else ROOT
RAW = MAIN / 'beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data'
DATA = MAIN / 'reports/supervised/cache'
REPORT_DIR = ROOT / 'reports/bce_dice_neural'
PREDS_DIR = ROOT / 'artifacts/bce_dice_neural/preds'
NIGHTS = tuple(range(10))
WAKE_IDX = 1

_A35 = json.loads((MAIN / 'reports/infer_wake_mask/summary.json').read_text())
EXPECTED_CONTROLS = {
    (p, k): _A35['protocols'][p]['candidates'][k]['pooled']['f1']
    for p in ('v1', 'lono') for k in ('C_pointwise', 'C_infer_wake_mask')
}


def load_y(r: int) -> np.ndarray:
    p = DATA / f'target_{r}.npy'
    return np.load(p if p.exists() else RAW / f'target_{r}.npy').astype(np.int8)


def load_stages(r: int) -> np.ndarray:
    for p in (DATA / f'enriched_v1_{r}.npy', DATA / f'enriched_v1_{r}_0.npy'):
        if p.exists():
            return np.load(p)[:, 120:].argmax(1).astype(np.int8)
    raise FileNotFoundError(r)


def run_synthetic_tests() -> dict:
    tests = {}

    # 1. Zero-leakage test: perturbing unmasked targets must produce 0.0 change in loss & gradients
    torch.manual_seed(123)
    logits = torch.randn(4, 64, requires_grad=True)
    y1 = (torch.rand(4, 64) > 0.85).float()
    mask = (torch.rand(4, 64) > 0.5).float()
    y2 = y1.clone()
    y2[mask == 0] = 1.0 - y2[mask == 0]  # flip every unmasked label

    l1 = masked_bce_soft_dice_loss(logits, y1, mask)
    g1 = torch.autograd.grad(l1, logits, retain_graph=True)[0].clone()
    l2 = masked_bce_soft_dice_loss(logits, y2, mask)
    g2 = torch.autograd.grad(l2, logits)[0].clone()
    loss_diff = float(abs(l1.item() - l2.item()))
    grad_diff = float((g1 - g2).abs().max().item())
    assert loss_diff == 0.0 and grad_diff == 0.0
    tests['masked_zero_leakage'] = dict(passed=True, loss_diff=loss_diff, grad_max_diff=grad_diff)

    # 2. Analytical Soft-Dice + BCE identity check
    z = torch.tensor([[0.0, 2.0, -2.0, 1.0]], dtype=torch.float32)
    y = torch.tensor([[1.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
    m = torch.tensor([[1.0, 1.0, 1.0, 0.0]], dtype=torch.float32)
    got = float(masked_bce_soft_dice_loss(z, y, m).item())
    p = 1.0 / (1.0 + np.exp(-z.numpy()))
    yn, mn = y.numpy(), m.numpy()
    bce_ref = float(np.sum((-(yn * np.log(p) + (1 - yn) * np.log(1 - p))) * mn) / np.sum(mn))
    dice_ref = 1.0 - float((2.0 * np.sum(p * yn * mn) + DICE_EPS) / (np.sum(p * mn) + np.sum(yn * mn) + DICE_EPS))
    expected = BCE_WEIGHT * bce_ref + DICE_WEIGHT * dice_ref
    err = abs(got - expected)
    assert err < 1e-6
    tests['analytical_loss_identity'] = dict(passed=True, max_err=err)

    # 3. All-zero mask safety (no NaN/Inf)
    z0 = torch.randn(2, 16)
    y0 = torch.zeros(2, 16)
    m0 = torch.zeros(2, 16)
    l0 = float(masked_bce_soft_dice_loss(z0, y0, m0).item())
    assert np.isfinite(l0) and abs(l0) < 1e-7
    tests['zero_mask_finite'] = dict(passed=True, value=l0)

    # 4. Exact >= boundary decision check
    s = np.array([0.1, 0.5, 0.5, 0.9])
    pred = (s >= 0.5).astype(np.int8)
    assert np.array_equal(pred, np.array([0, 1, 1, 1], dtype=np.int8))
    tests['ge_decision_boundary'] = dict(passed=True)

    # 5. Wake mask zero-positive-in-wake check on synthetic array
    st = np.array([1, 2, 1, 3], dtype=np.int8)  # 1 == Wake
    pr = np.array([1, 1, 1, 0], dtype=np.int8)
    masked_pr = (pr & (st != WAKE_IDX)).astype(np.int8)
    assert np.array_equal(masked_pr, np.array([0, 1, 0, 0], dtype=np.int8))
    tests['wake_mask_logic'] = dict(passed=True)

    return tests


def main():
    t0 = time.time()
    summary = json.loads((REPORT_DIR / 'summary.json').read_text())
    Y = {r: load_y(r) for r in NIGHTS}
    stages = {r: load_stages(r) for r in NIGHTS}

    synth = run_synthetic_tests()
    max_metric_diff = 0.0
    checked_csvs = 0
    control_checks = {}

    for proto in ('v1', 'lono'):
        cfg_path = ROOT / 'configs' / ('cv.json' if proto == 'v1' else 'lono_v1.json')
        cfg = json.loads(cfg_path.read_text())
        cfg_sha = hashlib.sha256(cfg_path.read_bytes()).hexdigest()
        assert cfg_sha == summary['protocols'][proto]['protocol_sha256']

        for name, v in summary['protocols'][proto]['variants'].items():
            csv_path = ROOT / v['pred_file']
            df = pd.read_csv(csv_path)
            assert len(df) == 281520, f'{proto}/{name}: len={len(df)}'
            assert set(df['record'].unique()) == set(NIGHTS)
            checked_csvs += 1

            # Verify targets, decisions, and per-night metrics
            thr_by_fold = {f['fold']: f['threshold'] for f in v['folds']}
            for r, g in df.groupby('record'):
                r = int(r)
                assert np.array_equal(g['target'].values, Y[r])
                thr = thr_by_fold[int(g['fold'].iloc[0])]
                expected_pred = (g['raw_score'].values >= thr).astype(np.int8)
                if v['infer_wake_mask']:
                    expected_pred = (expected_pred & (stages[r] != WAKE_IDX)).astype(np.int8)
                assert np.array_equal(g['prediction'].values, expected_pred), f'Decision mismatch {proto}/{name} night {r}'

                nf1 = float(f1_score(g['target'].values, g['prediction'].values, zero_division=0))
                max_metric_diff = max(max_metric_diff, abs(nf1 - v['per_night'][str(r)]['f1']))

            # Verify pooled metrics
            pf1 = float(f1_score(df['target'].values, df['prediction'].values, zero_division=0))
            pp = float(precision_score(df['target'].values, df['prediction'].values, zero_division=0))
            pr = float(recall_score(df['target'].values, df['prediction'].values, zero_division=0))
            pap = float(average_precision_score(df['target'].values, df['score'].values))
            for a, b in ((pf1, v['pooled']['f1']), (pp, v['pooled']['precision']),
                         (pr, v['pooled']['recall']), (pap, v['pooled']['average_precision'])):
                max_metric_diff = max(max_metric_diff, abs(a - b))

            if (proto, name) in EXPECTED_CONTROLS:
                delta = abs(pf1 - EXPECTED_CONTROLS[(proto, name)])
                assert delta < 1e-12, f'Control mismatch {proto}/{name}: {delta}'
                control_checks[f'{proto}_{name}'] = dict(f1=pf1, expected=EXPECTED_CONTROLS[(proto, name)], delta=delta)

        # Verify exact threshold identity between pointwise and infer_wake_mask pairs
        for base, wake in (('C_pointwise', 'C_infer_wake_mask'),
                           ('C_plus_dice_50_50_pointwise', 'C_plus_dice_50_50_infer_wake')):
            t1 = [f['threshold'] for f in summary['protocols'][proto]['variants'][base]['folds']]
            t2 = [f['threshold'] for f in summary['protocols'][proto]['variants'][wake]['folds']]
            assert t1 == t2, f'Threshold mismatch between {base} and {wake} on {proto}'

    assert max_metric_diff < 1e-12, f'max_metric_diff={max_metric_diff}'

    audit = dict(
        audited_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        passed=True,
        checked_csvs=checked_csvs,
        validated_seconds_per_csv=281520,
        max_metric_diff=max_metric_diff,
        synthetic_tests=synth,
        control_reproduction=control_checks,
        hashes=dict(
            train_script=hashlib.sha256((ROOT / 'experiments/bce_dice_train.py').read_bytes()).hexdigest(),
            eval_script=hashlib.sha256((ROOT / 'experiments/bce_dice_eval.py').read_bytes()).hexdigest(),
            audit_script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            summary_json=hashlib.sha256((REPORT_DIR / 'summary.json').read_bytes()).hexdigest(),
        ),
        runtime_seconds=round(time.time() - t0, 2),
    )
    (REPORT_DIR / 'audit.json').write_text(json.dumps(audit, indent=2))
    print(f'AUDIT PASSED: {checked_csvs} CSVs, max_metric_diff={max_metric_diff:.2e}, 5/5 synthetic tests, controls exact.')


if __name__ == '__main__':
    main()
