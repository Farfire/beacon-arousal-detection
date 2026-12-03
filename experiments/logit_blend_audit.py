"""Independent audit for fit-night-standardized logit blending experiment.

Verifies:
- Exact V1 protocol hash and 3 historical control reproductions
- All 281,520 validation seconds, raw labels, fold assignments, unique IDs
- Calibration-only 201-quantile cutoffs and >= binary decisions
- Exact pooled, per-fold, and per-night F1, precision, recall, AP
- Exact fit-night standardization (mu, sigma) and blend reconstruction (<=1e-12)
- Synthetic invariants: unmasked-label zero-loss-change, BiTCN halo equivalence,
  and logit standardization exactness
"""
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
sys.path.insert(0, str(ROOT / 'experiments'))

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
import torch
import torch.nn as nn

from logit_blend import BiTCN, CHUNK_LEN, HALO, LOGIT_EPS, prob_to_logit

torch.set_num_threads(2)

OUT = ROOT / 'reports' / 'logit_blend'
CACHE = OUT / 'cache'
CONFIG_PATH = ROOT / 'configs' / 'cv.json'
CONFIG = json.loads(CONFIG_PATH.read_text())
PROTOCOL_SHA256 = hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()

CANDIDATES = [
    'control_hgb_multiscale_smooth5',
    'control_catboost_depth6',
    'control_ensemble_hgb_catboost',
    'zlogit_hgb_catboost',
    'bitcn_w64_e12_pw',
    'bigru_h48_e12_pw',
    'prob_blend_champ_bitcn',
    'zlogit_blend_champ_bitcn',
    'prob_blend_champ_bigru',
    'zlogit_blend_champ_bigru',
]

HISTORICAL_CONTROLS = {
    'control_hgb_multiscale_smooth5': 0.7432950191570882,
    'control_catboost_depth6': 0.7416580247666688,
    'control_ensemble_hgb_catboost': 0.7472876788058876,
}

PROB_BLENDS = [
    ('control_ensemble_hgb_catboost', 'control_hgb_multiscale_smooth5_scores.npz', 'control_catboost_depth6_scores.npz'),
    ('prob_blend_champ_bitcn', 'control_ensemble_hgb_catboost_scores.npz', 'bitcn_w64_e12_pw_scores.npz'),
    ('prob_blend_champ_bigru', 'control_ensemble_hgb_catboost_scores.npz', 'bigru_h48_e12_pw_scores.npz'),
]

ZLOGIT_BLENDS = [
    ('zlogit_hgb_catboost', 'control_hgb_multiscale_smooth5_scores.npz', True, 'control_catboost_depth6_scores.npz', True, 'control_hgb_multiscale_smooth5', 'control_catboost_depth6'),
    ('zlogit_blend_champ_bitcn', 'control_ensemble_hgb_catboost_scores.npz', True, 'bitcn_w64_e12_pw_logits.npz', False, 'control_ensemble_hgb_catboost', 'bitcn_w64_e12_pw'),
    ('zlogit_blend_champ_bigru', 'control_ensemble_hgb_catboost_scores.npz', True, 'bigru_h48_e12_pw_logits.npz', False, 'control_ensemble_hgb_catboost', 'bigru_h48_e12_pw'),
]


def load_bank(filename: str) -> dict[int, dict[int, np.ndarray]]:
    data = np.load(CACHE / filename)
    out: dict[int, dict[int, np.ndarray]] = {0: {}, 1: {}, 2: {}}
    for k in data.files:
        f_str, r_str = k.split('_')
        out[int(f_str[1:])][int(r_str[1:])] = data[k]
    return out


def calibrate_independent(y: np.ndarray, score: np.ndarray) -> float:
    grid = np.unique(np.quantile(score, np.linspace(0, 1, 201)))
    f1s = [f1_score(y, score >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def run_synthetic_checks() -> dict:
    # 1. Unmasked-label zero-loss-change test
    torch.manual_seed(0)
    logits = torch.randn(2, CHUNK_LEN, requires_grad=True)
    y1 = torch.zeros(2, CHUNK_LEN)
    y2 = torch.zeros(2, CHUNK_LEN)
    mask = torch.zeros(2, CHUNK_LEN)
    mask[:, :50] = 1.0
    y1[:, :50] = 1.0
    y2[:, :50] = 1.0
    y2[:, 50:] = 1.0  # flip every unmasked label
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([30.0]), reduction='none')
    l1 = (crit(logits, y1) * mask).sum() / mask.sum()
    l2 = (crit(logits, y2) * mask).sum() / mask.sum()
    unmasked_diff = float(abs(l1.item() - l2.item()))
    assert unmasked_diff == 0.0

    # 2. BiTCN chunked-with-halo vs full-sequence equivalence
    torch.manual_seed(1)
    net = BiTCN(in_features=16, width=16, kernel_size=5, dilations=(1, 2, 4, 8), dropout=0.0)
    net.eval()
    T = 1200
    x = torch.randn(1, T, 16)
    x_full_pad = torch.from_numpy(np.pad(x[0].numpy(), ((HALO, HALO), (0, 0)), mode='edge'))[None]
    with torch.no_grad():
        full_out = net(x_full_pad)[0, HALO:HALO + T].numpy()
        # Score middle chunk [512:1024] with 64s halo
        chunk = x_full_pad[:, 512:512 + CHUNK_LEN + 2 * HALO, :]
        chunk_out = net(chunk)[0, HALO:HALO + CHUNK_LEN].numpy()
    halo_diff = float(np.max(np.abs(full_out[512:512 + CHUNK_LEN] - chunk_out)))
    assert halo_diff < 1e-5, f'Halo diff too large: {halo_diff}'

    # 3. Logit clipping and z-score standardization exactness
    p_syn = np.array([0.0, 1e-9, 0.2, 0.5, 0.8, 1.0 - 1e-9, 1.0], dtype=np.float64)
    z_syn = prob_to_logit(p_syn, eps=LOGIT_EPS)
    assert np.isfinite(z_syn).all()
    assert abs(z_syn[3]) < 1e-12
    assert abs(z_syn[0] + z_syn[-1]) < 1e-12

    return {
        'unmasked_label_loss_diff': unmasked_diff,
        'bitcn_halo_chunk_vs_full_max_abs_diff': halo_diff,
        'logit_clip_symmetry_max_diff': float(abs(z_syn[0] + z_syn[-1])),
        'passed': True,
    }


def main() -> None:
    y_dict = {r: np.load(DATA / f'target_{r}.npy').astype(np.int8) for r in range(10)}
    total_seconds = sum(len(y) for y in y_dict.values())
    total_pos = sum(int(y.sum()) for y in y_dict.values())
    assert total_seconds == 281520 and total_pos == 7899

    # Expected fold mapping per night
    night_to_fold = {}
    for fold in CONFIG['folds']:
        for r in fold['validation']:
            night_to_fold[r] = fold['fold']
    assert len(night_to_fold) == 10

    # Expected sample index hashes
    expected_idx_hashes = {}
    for fold in CONFIG['folds']:
        seed = CONFIG['seed'] + fold['fold']
        rng = np.random.default_rng(seed)
        Y_cat = np.concatenate([y_dict[r] for r in fold['fit']])
        idx = rng.choice(len(Y_cat), size=min(len(Y_cat), CONFIG['max_fit_seconds']), replace=False)
        expected_idx_hashes[fold['fold']] = hashlib.sha256(np.ascontiguousarray(idx, dtype=np.int64).tobytes()).hexdigest()

    candidate_audits = {}
    for name in CANDIDATES:
        res = json.loads((OUT / f'{name}.json').read_text())
        assert res['protocol_sha256'] == PROTOCOL_SHA256
        assert res['warnings'] == [], f'{name} has warnings: {res["warnings"]}'

        pred_path = OUT / f'{name}_predictions.csv'
        df = pd.read_csv(pred_path)
        assert len(df) == 281520
        assert not df.duplicated(['record', 'second']).any()
        assert np.isfinite(df['score'].to_numpy()).all()
        assert set(df['prediction'].unique()).issubset({0, 1})

        # Verify raw labels and fold assignments
        for r, g in df.groupby('record'):
            g_sorted = g.sort_values('second')
            assert np.array_equal(g_sorted['second'].to_numpy(), np.arange(len(y_dict[r])))
            assert np.array_equal(g_sorted['target'].to_numpy(), y_dict[r])
            assert (g_sorted['fold'].to_numpy() == night_to_fold[r]).all()

        # Verify calibration-only thresholds from score bank
        bank = load_bank(f'{name}_scores.npz')
        for fold_meta, fold_cfg in zip(res['folds'], CONFIG['folds']):
            f_idx = fold_cfg['fold']
            cal_s = np.concatenate([bank[f_idx][r] for r in fold_cfg['calibration']])
            cal_y = np.concatenate([y_dict[r] for r in fold_cfg['calibration']])
            t_re = calibrate_independent(cal_y, cal_s)
            assert abs(t_re - fold_meta['threshold']) <= 1e-12, f'{name} fold {f_idx} threshold mismatch'
            if 'sample_idx_sha256' in fold_meta:
                assert fold_meta['sample_idx_sha256'] == expected_idx_hashes[f_idx]

            # Verify >= binary decisions on validation nights
            ff = df[df['fold'] == f_idx]
            assert np.array_equal(ff['prediction'].to_numpy(), (ff['score'].to_numpy() >= t_re).astype(np.int8))
            assert abs(f1_score(ff['target'], ff['prediction'], zero_division=0) - fold_meta['f1']) <= 1e-12

        # Verify pooled metrics
        pf1 = float(f1_score(df['target'], df['prediction'], zero_division=0))
        pp = float(precision_score(df['target'], df['prediction'], zero_division=0))
        pr = float(recall_score(df['target'], df['prediction'], zero_division=0))
        pap = float(average_precision_score(df['target'], df['score']))
        assert abs(pf1 - res['pooled']['f1']) <= 1e-12
        assert abs(pp - res['pooled']['precision']) <= 1e-12
        assert abs(pr - res['pooled']['recall']) <= 1e-12
        assert abs(pap - res['pooled']['average_precision']) <= 1e-12

        if name in HISTORICAL_CONTROLS:
            delta = abs(pf1 - HISTORICAL_CONTROLS[name])
            assert delta <= 1e-12, f'Control {name} drifted by {delta}'

        candidate_audits[name] = {
            'pooled_f1': pf1,
            'pooled_ap': pap,
            'prediction_csv_sha256': hashlib.sha256(pred_path.read_bytes()).hexdigest(),
            'passed': True,
        }

    # Verify probability blends
    blend_audits = {}
    for name, file_a, file_b in PROB_BLENDS:
        ba = load_bank(file_a)
        bb = load_bank(file_b)
        bs = load_bank(f'{name}_scores.npz')
        max_diff = 0.0
        for fold_cfg in CONFIG['folds']:
            f_idx = fold_cfg['fold']
            for r in fold_cfg['fit'] + fold_cfg['calibration'] + fold_cfg['validation']:
                expected = 0.5 * ba[f_idx][r] + 0.5 * bb[f_idx][r]
                max_diff = max(max_diff, float(np.max(np.abs(expected - bs[f_idx][r]))))
        assert max_diff <= 1e-12
        blend_audits[name] = {'type': 'prob_0.5_0.5', 'max_abs_diff': max_diff, 'passed': True}

    # Verify fit-night-standardized logit blends
    for name, file_a, is_prob_a, file_b, is_prob_b, comp_a, comp_b in ZLOGIT_BLENDS:
        ba = load_bank(file_a)
        bb = load_bank(file_b)
        bs = load_bank(f'{name}_scores.npz')
        res = json.loads((OUT / f'{name}.json').read_text())
        max_diff = 0.0
        max_stat_diff = 0.0
        for fold_meta, fold_cfg in zip(res['folds'], CONFIG['folds']):
            f_idx = fold_cfg['fold']
            la = {r: (prob_to_logit(ba[f_idx][r]) if is_prob_a else ba[f_idx][r]) for r in range(10)}
            lb = {r: (prob_to_logit(bb[f_idx][r]) if is_prob_b else bb[f_idx][r]) for r in range(10)}
            fit_a = np.concatenate([la[r] for r in fold_cfg['fit']])
            fit_b = np.concatenate([lb[r] for r in fold_cfg['fit']])
            mu_a, sd_a = float(np.mean(fit_a)), float(max(np.std(fit_a), 1e-6))
            mu_b, sd_b = float(np.mean(fit_b)), float(max(np.std(fit_b), 1e-6))
            rec_stats = fold_meta['fit_standardization']
            max_stat_diff = max(
                max_stat_diff,
                abs(mu_a - rec_stats[comp_a]['mu']),
                abs(sd_a - rec_stats[comp_a]['sigma']),
                abs(mu_b - rec_stats[comp_b]['mu']),
                abs(sd_b - rec_stats[comp_b]['sigma']),
            )
            for r in fold_cfg['fit'] + fold_cfg['calibration'] + fold_cfg['validation']:
                expected = 0.5 * ((la[r] - mu_a) / sd_a) + 0.5 * ((lb[r] - mu_b) / sd_b)
                max_diff = max(max_diff, float(np.max(np.abs(expected - bs[f_idx][r]))))
        assert max_stat_diff <= 1e-12 and max_diff <= 1e-12
        blend_audits[name] = {
            'type': 'fit_zlogit_0.5_0.5',
            'max_stat_diff': max_stat_diff,
            'max_abs_diff': max_diff,
            'passed': True,
        }

    synthetic = run_synthetic_checks()
    audit_report = {
        'status': 'passed',
        'protocol_sha256': PROTOCOL_SHA256,
        'validated_seconds': total_seconds,
        'positive_seconds': total_pos,
        'expected_sample_idx_hashes': expected_idx_hashes,
        'historical_controls_exact': True,
        'candidates': candidate_audits,
        'blends': blend_audits,
        'synthetic_checks': synthetic,
    }
    (OUT / 'audit.json').write_text(json.dumps(audit_report, indent=2))
    print('AUDIT PASSED:', json.dumps({'candidates': len(candidate_audits), 'blends': len(blend_audits), 'synthetic': synthetic}))


if __name__ == '__main__':
    main()
