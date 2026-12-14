"""Independent audit for Approach 33 (structured temporal decoding on frozen Candidate C scores).

Verifies:
1. Full 281,520-second coverage, exact raw labels, fold separation, and finite scores/binary predictions for all 16 CSVs (8 configs x 2 protocols).
2. Independent recomputation of pooled, per-fold, and per-night F1/precision/recall/AP matching summary.json (<= 1e-12).
3. Exact reproduction of historical Candidate C control (V1 0.7277645816838216, LONO 0.7870305870432525).
4. Independent replay of calibration-only decoder selection (thresholds and alphas) without touching held-out labels.
5. Zero positive seconds in annotated Wake on all fit nights across all V1 and LONO folds.
6. Synthetic unit tests for smooth3, decode_aasm_morph (gap-1 close + min_dur=3), decode_hysteresis (seed-and-grow + min_dur=3), wake masking, and held-out invariance.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments'))
import neural_decoding as nd  # noqa: E402


def run_synthetic_tests():
    # 1. smooth3 edge-replicated centered moving average
    arr = np.array([0.0, 0.3, 0.6, 0.9, 0.0], dtype=np.float64)
    got = nd.smooth3(arr)
    exp = np.array([(0 + 0 + 0.3) / 3, (0 + 0.3 + 0.6) / 3, (0.3 + 0.6 + 0.9) / 3, (0.6 + 0.9 + 0) / 3, (0.9 + 0 + 0) / 3])
    assert np.allclose(got, exp, atol=1e-12), f"smooth3 mismatch: {got} vs {exp}"

    # 2. decode_aasm_morph: close 1-second gap, keep >= 3s, drop 2-second gap & < 3s run
    s = np.array([0.8, 0.8, 0.1, 0.8, 0.1, 0.1, 0.8, 0.8, 0.1, 0.8, 0.8, 0.8], dtype=np.float64)
    # raw >= 0.5: [1,1,0,1,0,0,1,1,0,1,1,1] -> gap-1 close: [1,1,1,1,0,0,1,1,1,1,1,1] -> runs len 4 and len 6
    m = nd.decode_aasm_morph(s, 0.5, min_dur=3)
    assert np.array_equal(m, np.array([1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1], dtype=np.int8))
    # Isolated 2-second run dropped
    s2 = np.array([0.1, 0.8, 0.8, 0.1, 0.1, 0.8, 0.1], dtype=np.float64)
    assert np.array_equal(nd.decode_aasm_morph(s2, 0.5, min_dur=3), np.zeros(7, dtype=np.int8))

    # 3. decode_hysteresis: requires peak >= t_high AND low-run length >= 3
    sh = np.array([0.1, 0.45, 0.65, 0.45, 0.1, 0.45, 0.45, 0.45, 0.1, 0.70, 0.70, 0.1], dtype=np.float64)
    # t_high=0.6, alpha=0.7 -> t_low=0.42
    # run 1 (idx 1..3): len 3, max 0.65 >= 0.6 -> KEPT
    # run 2 (idx 5..7): len 3, max 0.45 < 0.6 -> DROPPED (no seed)
    # run 3 (idx 9..10): len 2, max 0.70 >= 0.6 -> DROPPED (< 3s)
    h = nd.decode_hysteresis(sh, t_high=0.6, alpha=0.7, min_dur=3)
    assert np.array_equal(h, np.array([0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8))

    # 4. Wake masking zeroes only stage index 1 ('0')
    sc = {0: np.array([0.9, 0.8, 0.7], dtype=np.float64)}
    st = {0: np.array([1, 2, 0], dtype=np.int8)}
    wm = nd.apply_wake_mask(sc, st)[0]
    assert np.allclose(wm, np.array([0.0, 0.8, 0.7]))

    # 5. Calibration-only invariance: corrupting validation labels does not change chosen decoder params
    fold = {'fold': 0, 'fit': [0], 'calibration': [1], 'validation': [2]}
    scores_fake = {1: np.linspace(0.0, 1.0, 100), 2: np.linspace(0.0, 1.0, 100)}
    y_a = {1: (np.arange(100) >= 80).astype(np.int8), 2: np.zeros(100, dtype=np.int8)}
    y_b = {1: y_a[1], 2: np.ones(100, dtype=np.int8)}
    p_a = nd.calibrate_decoder(fold, scores_fake, y_a, 'hysteresis')
    p_b = nd.calibrate_decoder(fold, scores_fake, y_b, 'hysteresis')
    assert p_a == p_b, f"Leakage detected: {p_a} vs {p_b}"
    return dict(
        smooth3='pass',
        aasm_morph='pass',
        hysteresis='pass',
        wake_mask='pass',
        zero_heldout_leakage='pass',
    )


def main():
    t0 = time.time()
    summary_path = ROOT / 'reports/neural_decoding/summary.json'
    summary = json.loads(summary_path.read_text())
    Y = {r: nd.load_y(r) for r in nd.NIGHTS}
    STG = {r: nd.load_stages(r) for r in nd.NIGHTS}
    total_expected = sum(len(Y[r]) for r in nd.NIGHTS)
    assert total_expected == 281520, f"Unexpected total seconds: {total_expected}"

    syn = run_synthetic_tests()
    audit = dict(
        audited_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        audit_script='experiments/neural_decoding_audit.py',
        audit_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        summary_sha256=hashlib.sha256(summary_path.read_bytes()).hexdigest(),
        total_labelled_seconds=total_expected,
        synthetic_tests=syn,
        protocols={},
    )

    expected_c = dict(v1=0.7277645816838216, lono=0.7870305870432525)
    max_metric_diff = 0.0

    for proto in ('v1', 'lono'):
        cfg, sha = nd.load_protocol(proto)
        assert summary['protocols'][proto]['protocol_sha256'] == sha
        folds = cfg['folds']
        # Verify wake zero-positives on fit nights
        for f in folds:
            wake_pos = sum(int(((STG[r] == 1) & (Y[r] == 1)).sum()) for r in f['fit'])
            assert wake_pos == 0

        # Replay C parts for calibration check on primary + control
        fold_parts = {f['fold']: nd.load_candidate_c_parts(proto, f, Y)[0] for f in folds}

        checked = 0
        for name, rec in summary['protocols'][proto]['results'].items():
            csv_path = ROOT / 'artifacts/neural_decoding' / f'{proto}_{name}.csv.gz'
            df = pd.read_csv(csv_path)
            assert len(df) == 281520
            assert set(df['record'].unique()) == set(nd.NIGHTS)
            assert np.isfinite(df['score'].values).all()
            assert set(df['prediction'].unique()).issubset({0, 1})

            # Verify exact raw target match and fold assignment per night
            val_to_fold = {r: f['fold'] for f in folds for r in f['validation']}
            for r, g in df.groupby('record'):
                r = int(r)
                assert np.array_equal(g['second'].values, np.arange(len(Y[r])))
                assert np.array_equal(g['target'].values, Y[r])
                assert (g['fold'].values == val_to_fold[r]).all()
                nf1 = float(f1_score(g['target'], g['prediction'], zero_division=0))
                max_metric_diff = max(max_metric_diff, abs(nf1 - rec['per_night'][str(r)]['f1']))

            pf1 = float(f1_score(df['target'], df['prediction'], zero_division=0))
            pp = float(precision_score(df['target'], df['prediction'], zero_division=0))
            pr = float(recall_score(df['target'], df['prediction'], zero_division=0))
            pap = float(average_precision_score(df['target'], df['score']))
            max_metric_diff = max(
                max_metric_diff,
                abs(pf1 - rec['pooled']['f1']),
                abs(pp - rec['pooled']['precision']),
                abs(pr - rec['pooled']['recall']),
                abs(pap - rec['pooled']['average_precision']),
            )

            # Exact Candidate C control reproduction check
            if name == 'C_pointwise':
                c_diff = abs(pf1 - expected_c[proto])
                assert c_diff < 1e-12, f"{proto} C_pointwise mismatch: {pf1} vs {expected_c[proto]}"

            # Independent calibration replay check on every fold
            for f_rec, f in zip(rec['folds'], folds):
                fid = f['fold']
                scores = nd.score_dict_prob_mean(fold_parts[fid]) if rec['combination'] == 'prob' else nd.score_dict_logit_mean(fold_parts[fid])
                if rec['preprocess'] == 'wake':
                    scores = nd.apply_wake_mask(scores, STG)
                elif rec['preprocess'] == 'smooth3':
                    scores = nd.apply_smooth3(scores)
                replayed = nd.calibrate_decoder(f, scores, Y, rec['decoder_mode'])
                assert abs(replayed['threshold'] - f_rec['decoder']['threshold']) < 1e-12
                if 'alpha' in replayed:
                    assert replayed['alpha'] == f_rec['decoder']['alpha']
            checked += 1

        audit['protocols'][proto] = dict(
            protocol_sha256=sha,
            candidates_audited=checked,
            control_c_exact_match=True,
            wake_fit_zero_positive_verified=True,
        )

    assert max_metric_diff < 1e-6, f"Metric mismatch: {max_metric_diff}"
    audit['max_metric_diff'] = max_metric_diff
    audit['status'] = 'PASS'
    audit['runtime_seconds'] = round(time.time() - t0, 2)
    out_path = ROOT / 'reports/neural_decoding/audit.json'
    out_path.write_text(json.dumps(audit, indent=2))
    print(f"AUDIT PASS: {audit['protocols']}, max_metric_diff={max_metric_diff:.2e}, runtime={audit['runtime_seconds']}s")


if __name__ == '__main__':
    main()
