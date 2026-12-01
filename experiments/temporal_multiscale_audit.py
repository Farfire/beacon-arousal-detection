"""Independent audit of temporal_multiscale V1 results, controls, blends, and invariants."""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '2'

from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
MAIN_ROOT = ROOT.parent.parent if ROOT.parent.name == '.worktrees' else ROOT
DATA = MAIN_ROOT / 'beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data'
OUT = ROOT / 'reports' / 'temporal_multiscale'
CACHE = OUT / 'cache'
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
import torch
import torch.nn as nn

from temporal_multiscale import BiTCN, CHUNK_LEN, HALO, build_chunks

EXPECTED_PROTOCOL_SHA256 = '9d5825f10315fc6dee6042eec354459c468b4706ac883f555a2a476ab05e0c15'
CANDIDATES = [
    'control_hgb_multiscale_smooth5',
    'control_catboost_depth6',
    'control_ensemble_hgb_catboost',
    'bitcn_multiscale_502',
    'bitcn_multiscale_382_norm',
    'bigru_multiscale_502',
    'blend_hgb_bitcn502',
    'blend_hgb_bitcn382',
    'blend_hgb_bigru502',
    'blend_champ_bitcn502',
    'blend_champ_bigru502',
]
BLENDS = {
    'control_ensemble_hgb_catboost': ('control_hgb_multiscale_smooth5', 'control_catboost_depth6'),
    'blend_hgb_bitcn502': ('control_hgb_multiscale_smooth5', 'bitcn_multiscale_502'),
    'blend_hgb_bitcn382': ('control_hgb_multiscale_smooth5', 'bitcn_multiscale_382_norm'),
    'blend_hgb_bigru502': ('control_hgb_multiscale_smooth5', 'bigru_multiscale_502'),
    'blend_champ_bitcn502': ('control_ensemble_hgb_catboost', 'bitcn_multiscale_502'),
    'blend_champ_bigru502': ('control_ensemble_hgb_catboost', 'bigru_multiscale_502'),
}


def ind_calibrate(y: np.ndarray, s: np.ndarray) -> float:
    grid = np.unique(np.quantile(s, np.linspace(0.0, 1.0, 201)))
    best_t, best_f1 = float(grid[0]), -1.0
    for t in grid:
        f = float(f1_score(y, s >= t, zero_division=0))
        if f > best_f1:
            best_f1 = f
            best_t = float(t)
    return best_t


def check_metrics_close(a: dict, b: dict, tol: float = 1e-11) -> None:
    for k in ('f1', 'precision', 'recall', 'average_precision'):
        assert abs(a[k] - b[k]) <= tol, f'Mismatch {k}: {a[k]} vs {b[k]}'
    for k in ('seconds', 'positive_seconds', 'predicted_positive_seconds'):
        assert int(a[k]) == int(b[k]), f'Mismatch {k}: {a[k]} vs {b[k]}'


def compute_metrics(y: np.ndarray, pred: np.ndarray, score: np.ndarray) -> dict:
    return {
        'f1': float(f1_score(y, pred, zero_division=0)),
        'precision': float(precision_score(y, pred, zero_division=0)),
        'recall': float(recall_score(y, pred, zero_division=0)),
        'average_precision': float(average_precision_score(y, score)),
        'seconds': int(len(y)),
        'positive_seconds': int(y.sum()),
        'predicted_positive_seconds': int(pred.sum()),
    }


def synthetic_invariants() -> dict:
    torch.set_num_threads(2)
    torch.manual_seed(7)
    # 1. Masked loss invariance to unmasked labels
    model = BiTCN(in_features=12, hidden=16, kernel_size=5, dilations=(1, 2, 4, 8), dropout=0.0)
    model.eval()
    x = torch.randn(2, CHUNK_LEN + 2 * HALO, 12)
    mask = torch.zeros(2, CHUNK_LEN)
    mask[:, ::5] = 1.0
    y1 = torch.zeros(2, CHUNK_LEN)
    y1[:, ::10] = 1.0
    y2 = y1.clone()
    y2[mask == 0] = 1.0 - y2[mask == 0]  # flip ALL unmasked labels

    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(5.0), reduction='none')
    logits = model(x)[:, HALO:HALO + CHUNK_LEN]
    l1 = (loss_fn(logits, y1) * mask).sum() / mask.sum()
    l2 = (loss_fn(logits, y2) * mask).sum() / mask.sum()
    loss_diff = float(torch.abs(l1 - l2).item())
    assert loss_diff == 0.0, f'Unmasked label leaked into loss: {loss_diff}'

    # 2. Chunked halo vs full-night exact equivalence for BiTCN (receptive field 60 <= HALO=64)
    rng = np.random.default_rng(123)
    seq = rng.standard_normal((1536, 12)).astype(np.float32)
    y_dummy = np.zeros(1536, dtype=np.int8)
    m_dummy = np.ones(1536, dtype=bool)
    cx, _, _ = build_chunks([seq], [y_dummy], [m_dummy])
    with torch.no_grad():
        full_in = np.pad(seq, ((HALO, HALO), (0, 0)), mode='edge')
        full_out = model(torch.from_numpy(full_in[None]))[0, HALO:HALO + 1536].numpy()
        chunk_out = model(torch.from_numpy(cx))[:, HALO:HALO + CHUNK_LEN].numpy().reshape(-1)
    max_chunk_diff = float(np.max(np.abs(full_out - chunk_out)))
    assert max_chunk_diff < 1e-5, f'Chunked vs full-sequence mismatch: {max_chunk_diff}'
    return {
        'masked_loss_unmasked_label_diff': loss_diff,
        'bitcn_chunk_vs_full_max_abs_diff': max_chunk_diff,
        'passed': True,
    }


def main() -> None:
    cv_path = ROOT / 'configs' / 'cv.json'
    cv_sha = hashlib.sha256(cv_path.read_bytes()).hexdigest()
    assert cv_sha == EXPECTED_PROTOCOL_SHA256, f'Protocol hash mismatch: {cv_sha}'
    cv = json.loads(cv_path.read_text())

    y_raw = {r: np.load(DATA / f'target_{r}.npy').astype(np.int8) for r in range(10)}
    total_sec = sum(len(v) for v in y_raw.values())
    total_pos = sum(int(v.sum()) for v in y_raw.values())
    assert total_sec == 281520 and total_pos == 7899

    # Expected V1 sample index hashes
    expected_idx_sha = {}
    for fold in cv['folds']:
        rng = np.random.default_rng(cv['seed'] + fold['fold'])
        Y_cat = np.concatenate([y_raw[r] for r in fold['fit']])
        idx = rng.choice(len(Y_cat), size=min(len(Y_cat), cv['max_fit_seconds']), replace=False)
        expected_idx_sha[fold['fold']] = hashlib.sha256(np.ascontiguousarray(idx, dtype=np.int64).tobytes()).hexdigest()

    val_fold_map = {r: fold['fold'] for fold in cv['folds'] for r in fold['validation']}

    audited = {}
    for name in CANDIDATES:
        jpath = OUT / f'{name}.json'
        cpath = OUT / f'{name}_predictions.csv'
        spath = CACHE / f'{name}_scores.npz'
        assert jpath.exists() and cpath.exists() and spath.exists(), f'Missing artifact for {name}'

        res = json.loads(jpath.read_text())
        assert res['status'] == 'complete'
        assert res['protocol_sha256'] == EXPECTED_PROTOCOL_SHA256

        df = pd.read_csv(cpath)
        assert len(df) == 281520
        assert not df.duplicated(['record', 'second']).any()
        assert np.isfinite(df['score'].to_numpy()).all()

        scores_npz = np.load(spath)

        # Verify fold calibration cutoffs, sample hashes, and fold metrics
        for fold_info, fold_cfg in zip(res['folds'], cv['folds']):
            f_idx = fold_cfg['fold']
            if 'fit_sample_idx_sha256' in fold_info:
                assert fold_info['fit_sample_idx_sha256'] == expected_idx_sha[f_idx]
            cal_s = np.concatenate([scores_npz[f'f{f_idx}_r{r}'] for r in fold_cfg['calibration']])
            cal_y = np.concatenate([y_raw[r] for r in fold_cfg['calibration']])
            t_ind = ind_calibrate(cal_y, cal_s)
            assert abs(t_ind - fold_info['threshold']) <= 1e-12, f'Threshold mismatch {name} f{f_idx}'

            sub_f = df[df['fold'] == f_idx]
            check_metrics_close(compute_metrics(sub_f['target'].to_numpy(), sub_f['prediction'].to_numpy(), sub_f['score'].to_numpy()), fold_info)

        # Verify per-night labels, fold assignment, >= decision, and metrics
        for r in range(10):
            sub_r = df[df['record'] == r].sort_values('second')
            assert np.array_equal(sub_r['second'].to_numpy(), np.arange(len(y_raw[r])))
            assert np.array_equal(sub_r['target'].to_numpy(), y_raw[r])
            assert (sub_r['fold'] == val_fold_map[r]).all()
            expected_pred = (sub_r['score'].to_numpy() >= sub_r['threshold'].to_numpy()).astype(np.int8)
            assert np.array_equal(sub_r['prediction'].to_numpy(), expected_pred)
            check_metrics_close(compute_metrics(sub_r['target'].to_numpy(), sub_r['prediction'].to_numpy(), sub_r['score'].to_numpy()), res['per_night'][str(r)])

        # Verify pooled metrics
        check_metrics_close(compute_metrics(df['target'].to_numpy(), df['prediction'].to_numpy(), df['score'].to_numpy()), res['pooled'])
        audited[name] = {
            'pooled_f1': res['pooled']['f1'],
            'precision': res['pooled']['precision'],
            'recall': res['pooled']['recall'],
            'average_precision': res['pooled']['average_precision'],
            'fold_f1': [f['f1'] for f in res['folds']],
            'warnings': len(res.get('warnings', [])),
        }

    # Verify exact 0.5/0.5 blend provenance
    blend_checks = {}
    for bname, (a_name, b_name) in BLENDS.items():
        sb = np.load(CACHE / f'{bname}_scores.npz')
        sa = np.load(CACHE / f'{a_name}_scores.npz')
        sc = np.load(CACHE / f'{b_name}_scores.npz')
        max_diff = 0.0
        for k in sb.files:
            max_diff = max(max_diff, float(np.max(np.abs(sb[k] - 0.5 * (sa[k] + sc[k])))))
        assert max_diff <= 1e-12, f'Blend mismatch {bname}: {max_diff}'
        blend_checks[bname] = {'components': [a_name, b_name], 'max_abs_diff': max_diff}

    # Verify historical V1 control reproduction
    control_checks = {
        'hgb_vs_historical_0.743295019': abs(audited['control_hgb_multiscale_smooth5']['pooled_f1'] - 0.7432950191570882),
        'catboost_vs_historical_0.741658025': abs(audited['control_catboost_depth6']['pooled_f1'] - 0.7416580247666688),
        'ensemble_vs_historical_0.747287679': abs(audited['control_ensemble_hgb_catboost']['pooled_f1'] - 0.7472876788058876),
    }

    synth = synthetic_invariants()

    report = {
        'status': 'passed',
        'protocol_sha256': cv_sha,
        'validated_seconds': total_sec,
        'positive_seconds': total_pos,
        'expected_fit_sample_idx_sha256': expected_idx_sha,
        'candidates_audited': len(CANDIDATES),
        'results': audited,
        'blend_checks': blend_checks,
        'control_checks': control_checks,
        'synthetic_invariants': synth,
        'audit_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (OUT / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print('AUDIT PASSED:', json.dumps({'control_checks': control_checks, 'synthetic': synth}, indent=2))


if __name__ == '__main__':
    main()
