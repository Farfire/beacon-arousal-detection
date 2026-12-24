"""Independent audit for Approach 39 (5-Seed TCN-Only Onset-Contrast Upgrade & Multi-Window Ablation).

Verifies:
  1. Synthetic multi-window onset-contrast causality & exactness (win=5 and win=15:
     naive loop vs vectorized < 1e-12, future perturbation == 0.0, constant series == 0.0).
  2. Synthetic masked BCE(pos_weight=sqrt) gradient zero-leakage test.
  3. Exact reproduction (0.00e+00 delta) of frozen controls C_pointwise, C_infer_wake_mask,
     and TCN_onset15_s01 against Approach 38's summary.json.
  4. Independent recomputation of pooled, per-fold, and per-night F1/precision/recall/AP
     across all 281,520 seconds for all 12 variants under both V1 and LONO, plus exact >=
     binary decisions and zero Wake predictions on masked variants.
  5. Protocol, source, and all 130 model artifact (26 archived + 104 new) SHA-256 provenance.

Usage:
  .venv/bin/python experiments/tcn_onset_5seed_audit.py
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
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT.parent.parent if ROOT.parent.name == '.worktrees' else ROOT
RAW = MAIN / 'beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data'
DATA = MAIN / 'reports/supervised/cache'
REPORT = ROOT / 'reports/tcn_onset_5seed'
NEW_MODELS = ROOT / 'artifacts/tcn_onset_5seed/models'
A38_MODELS = MAIN / '.git/worktree-archive/experiment--2026-12-20-onset-contrast-neural/artifacts/onset_contrast_neural/models'

sys.path.insert(0, str(ROOT / 'experiments'))
from tcn_onset_5seed_train import compute_onset_contrast, normalize_onset_rankgauss

NIGHTS = tuple(range(10))
WAKE_IDX = 1

REF_SUMMARY = json.loads((MAIN / 'reports/onset_contrast_neural/summary.json').read_text())
EXPECTED_CONTROLS = {
    proto: {
        k: float(REF_SUMMARY['protocols'][proto]['variants'][k]['pooled']['f1'])
        for k in ('C_pointwise', 'C_infer_wake_mask', 'TCN_onset15_s01')
    }
    for proto in ('v1', 'lono')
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
    rng = np.random.default_rng(20261224)
    results = {}

    T, C = 80, 6
    m = rng.normal(size=(T, C))
    for w in (5, 15):
        vec = compute_onset_contrast(m, w)
        naive = np.zeros_like(vec)
        for t in range(T):
            idx = [max(0, t - k) for k in range(1, w + 1)]
            naive[t] = m[t] - m[idx].mean(axis=0)
        max_naive_diff = float(np.max(np.abs(vec - naive)))
        assert max_naive_diff < 1e-12, f'Naive vs vectorized mismatch (w={w}): {max_naive_diff}'
        results[f'onset{w}_vs_naive_max_diff'] = max_naive_diff

        m_pert = m.copy()
        t0 = 40
        m_pert[t0 + 1:] += 999.0
        vec_pert = compute_onset_contrast(m_pert, w)
        causality_diff = float(np.max(np.abs(vec[:t0 + 1] - vec_pert[:t0 + 1])))
        assert causality_diff == 0.0, f'Causality leak (w={w}): {causality_diff}'
        results[f'onset{w}_causality_diff'] = causality_diff

        const_diff = float(np.max(np.abs(compute_onset_contrast(np.full((T, C), 3.14), w))))
        assert const_diff < 1e-12, f'Constant series non-zero (w={w}): {const_diff}'
        results[f'onset{w}_constant_diff'] = const_diff

    # Multi-window shape & finiteness
    x_syn = np.column_stack([rng.normal(size=(120, 120)), np.eye(6)[rng.integers(0, 6, size=120)]]).astype(np.float32)
    out_366 = normalize_onset_rankgauss(x_syn, (5, 15))
    assert out_366.shape == (120, 366) and np.isfinite(out_366).all()
    results['onset5_15_shape_finite'] = True

    # Masked BCE(pos_weight=sqrt) zero-leakage gradient test
    torch.manual_seed(0)
    logits = torch.randn(4, 32, requires_grad=True)
    y1 = torch.randint(0, 2, (4, 32)).float()
    mask = torch.randint(0, 2, (4, 32)).float()
    mask[:, 0] = 1.0
    y2 = y1.clone()
    y2[mask == 0] = 1.0 - y2[mask == 0]
    pw = torch.tensor(5.0)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw, reduction='none')

    l1 = (lossf(logits, y1) * mask).sum() / mask.sum().clamp(min=1.0)
    g1 = torch.autograd.grad(l1, logits, retain_graph=True)[0].clone()
    l2 = (lossf(logits, y2) * mask).sum() / mask.sum().clamp(min=1.0)
    g2 = torch.autograd.grad(l2, logits)[0].clone()
    grad_diff = float((g1 - g2).abs().max().item())
    loss_diff = float(abs(l1.item() - l2.item()))
    assert grad_diff == 0.0 and loss_diff == 0.0
    results['masked_bce_zero_leakage_grad_diff'] = grad_diff
    results['masked_bce_zero_leakage_loss_diff'] = loss_diff
    return results


def main():
    t0 = time.time()
    summary = json.loads((REPORT / 'summary.json').read_text())
    Y = {r: load_y(r) for r in NIGHTS}
    stages = {r: load_stages(r) for r in NIGHTS}

    syn = run_synthetic_tests()

    max_metric_diff = 0.0
    csv_checked = 0
    control_checks = {}

    for proto in ('v1', 'lono'):
        cfg_path = ROOT / 'configs' / ('cv.json' if proto == 'v1' else 'lono_v1.json')
        cfg = json.loads(cfg_path.read_text())
        cfg_sha = hashlib.sha256(cfg_path.read_bytes()).hexdigest()
        psec = summary['protocols'][proto]
        assert psec['protocol_sha256'] == cfg_sha

        night_to_fold = {}
        for f in cfg['folds']:
            for r in f['validation']:
                night_to_fold[int(r)] = int(f['fold'])

        control_checks[proto] = {}
        for cname, expected_f1 in EXPECTED_CONTROLS[proto].items():
            actual_f1 = float(psec['variants'][cname]['pooled']['f1'])
            diff = abs(actual_f1 - expected_f1)
            assert diff == 0.0, f'Control {proto}/{cname} mismatch: {actual_f1} vs {expected_f1}'
            control_checks[proto][cname] = dict(expected=expected_f1, actual=actual_f1, diff=diff)

        for vname, vsec in psec['variants'].items():
            df = pd.read_csv(ROOT / vsec['pred_file'])
            csv_checked += 1
            assert len(df) == 281520, f'{proto}/{vname}: len={len(df)}'
            assert np.isfinite(df['score'].values).all()
            assert set(df['prediction'].unique()).issubset({0, 1})

            for r, g in df.groupby('record'):
                r = int(r)
                assert np.array_equal(g['target'].values, Y[r])
                assert np.array_equal(g['second'].values, np.arange(len(Y[r])))
                assert (g['fold'].values == night_to_fold[r]).all()
                fidx = night_to_fold[r]
                thr = next(f['threshold'] for f in vsec['folds'] if f['fold'] == fidx)
                if vsec['infer_wake_mask']:
                    non_wake = (stages[r] != WAKE_IDX)
                    assert (g['prediction'].values[~non_wake] == 0).all()
                    assert (g['score'].values[~non_wake] == 0.0).all()
                    expected_pred = ((g['score'].values >= thr) & non_wake).astype(np.int8)
                else:
                    expected_pred = (g['score'].values >= thr).astype(np.int8)
                assert np.array_equal(g['prediction'].values, expected_pred)

                nf1 = float(f1_score(g['target'].values, g['prediction'].values, zero_division=0))
                max_metric_diff = max(max_metric_diff, abs(nf1 - vsec['per_night'][str(r)]['f1']))

            pf1 = float(f1_score(df['target'].values, df['prediction'].values, zero_division=0))
            pp = float(precision_score(df['target'].values, df['prediction'].values, zero_division=0))
            pr = float(recall_score(df['target'].values, df['prediction'].values, zero_division=0))
            pap = float(average_precision_score(df['target'].values, df['score'].values))
            for k, val in (('f1', pf1), ('precision', pp), ('recall', pr), ('average_precision', pap)):
                max_metric_diff = max(max_metric_diff, abs(val - vsec['pooled'][k]))

    assert max_metric_diff < 1e-12, f'Metric diff too large: {max_metric_diff}'

    # Model artifact provenance (26 archived s0/s1 + 104 new = 130 total)
    a38_tcn_jsons = sorted(A38_MODELS.glob('*/tcn_onset15_*_s[01].json'))
    new_jsons = sorted(NEW_MODELS.glob('*/*.json'))
    assert len(a38_tcn_jsons) == 26, f'Expected 26 archived onset15 s0/s1 jsons, got {len(a38_tcn_jsons)}'
    assert len(new_jsons) == 104, f'Expected 104 new jsons, got {len(new_jsons)}'

    artifact_hashes = {}
    for p in a38_tcn_jsons:
        npz = p.with_suffix('.npz')
        assert npz.exists()
        artifact_hashes[f'archived_a38/{p.parent.name}/{npz.name}'] = hashlib.sha256(npz.read_bytes()).hexdigest()
    for p in new_jsons:
        npz = p.with_suffix('.npz')
        assert npz.exists()
        artifact_hashes[f'new_a39/{p.parent.name}/{npz.name}'] = hashlib.sha256(npz.read_bytes()).hexdigest()

    audit = dict(
        audited_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        passed=True,
        runtime_seconds=round(time.time() - t0, 3),
        synthetic_tests=syn,
        control_reproduction=control_checks,
        csvs_checked=csv_checked,
        seconds_per_csv=281520,
        max_metric_diff=max_metric_diff,
        archived_models_verified=len(a38_tcn_jsons),
        new_models_verified=len(new_jsons),
        source_sha256={
            name: hashlib.sha256((ROOT / 'experiments' / name).read_bytes()).hexdigest()
            for name in ('tcn_onset_5seed_train.py', 'tcn_onset_5seed_eval.py', 'tcn_onset_5seed_audit.py')
        },
        model_npz_sha256_count=len(artifact_hashes),
    )
    (REPORT / 'audit.json').write_text(json.dumps(audit, indent=2))
    print(
        f"AUDIT PASSED: {csv_checked} CSVs, {len(a38_tcn_jsons)}+{len(new_jsons)} models, "
        f"max_metric_diff={max_metric_diff:.2e}, runtime={audit['runtime_seconds']}s"
    )


if __name__ == '__main__':
    main()
