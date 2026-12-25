"""Evaluate Approach 41. Usage: doctors_eval.py MODELS_DIR [--seeds 5]. CPU, 2 threads."""
import calib_stabilization_eval as A  # sets the 2-thread limit; frozen Approach 40 banks, metrics and calibration rules
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, f1_score

ROOT, NIGHTS = A.ROOT, A.NIGHTS
NEW = ('gru_o15', 'unet_o15bn', 'conformer_o15', 'sub4_tcn', 'sub4_gru')
OLD = ('gru_c', 'tcn_o15', 'tcn_o5_15', 'unet_c')
CONTROL = 'A40_both_temp_plugin_infer_wake'
CTRL_W = {'gru_c': 1 / 3, 'tcn_o15': 1 / 6, 'tcn_o5_15': 1 / 6, 'unet_c': 1 / 3}


def groups(*gs):
    return {m: 1 / len(gs) / len(g) for g in gs for m in g}


GRU, TCNS, UNET, CONF, SUB = ('gru_c', 'gru_o15'), ('tcn_o15', 'tcn_o5_15'), ('unet_c', 'unet_o15bn'), ('conformer_o15',), ('sub4_tcn', 'sub4_gru')
ALL = groups(GRU, TCNS, UNET, CONF, SUB)
HALF = {**{m: w / 2 for m, w in CTRL_W.items()}, 'sub4_tcn': .25, 'sub4_gru': .25}
# name: (weights, score calibration, threshold rule, 3 s smoothing)
VARIANTS = {CONTROL: (CTRL_W, 'temp', 'plugin', False), 'A41_all': (ALL, 'temp', 'plugin', False),
            'A41_no_sub4': (groups(GRU, TCNS, UNET, CONF), 'temp', 'plugin', False), 'A41_sub4_plus_control': (HALF, 'temp', 'plugin', False),
            'A41_all_platt': (ALL, 'platt', 'plugin', False), 'A41_all_smooth3': (ALL, 'temp', 'plugin', True),
            'A41_all_raw201': (ALL, 'temp', 'raw201', False), 'A41_all_plateau99': (ALL, 'temp', 'plateau99', False),
            'A41_onset_only': (groups(('gru_o15',), TCNS, ('unet_o15bn',), CONF, SUB), 'temp', 'plugin', False),
            'A41_all_selfthr': (ALL, 'temp', 'self', False),
            **{f'only_{m}': ({m: 1.}, 'temp', 'plugin', False) for m in OLD + NEW}}


FUSE = ('fuse4_tcn', 'fuse4_gru', 'fuse4_tcn_aug')
ALL42, NO_RAW = groups(GRU, TCNS, UNET, CONF, SUB, FUSE, ('raw_tcn',)), groups(GRU, TCNS, UNET, CONF, SUB, FUSE)


def enable42():
    """Add the Approach 42 members and variants (primary A42_all)."""
    global NEW
    NEW = NEW + FUSE + ('raw_tcn',)
    VARIANTS.update({'A42_all': (ALL42, 'temp', 'plugin', False), 'A42_no_raw': (NO_RAW, 'temp', 'plugin', False),
                     'A42_all_platt': (ALL42, 'platt', 'plugin', False), 'A42_all_plateau99': (ALL42, 'temp', 'plateau99', False),
                     'A42_all_selfthr': (ALL42, 'temp', 'self', False), **{f'only_{m}': ({m: 1.}, 'temp', 'plugin', False) for m in FUSE + ('raw_tcn',)}})


AUG = ('tcn_o15_aug', 'sub4_tcn_aug', 'fuse4_tcn_aug30', 'fuse4_gru_aug')
AUG43 = {m: .2 for m in AUG + ('fuse4_tcn_aug',)}
PLUS43 = {m: .5 * ALL42.get(m, 0) + .5 * AUG43.get(m, 0) for m in {**ALL42, **AUG43}}


def enable43():
    """Approach 42 plus the channel-dropout members (primary A43_aug)."""
    global NEW
    enable42()
    NEW = NEW + AUG
    half = {m: .5 * ALL.get(m, 0) + .5 * AUG43.get(m, 0) for m in {**ALL, **AUG43}}
    VARIANTS.update({'A43_aug': (AUG43, 'temp', 'plugin', False), 'A43_aug_platt': (AUG43, 'platt', 'plugin', False),
                     'A43_aug_plateau99': (AUG43, 'temp', 'plateau99', False), 'A43_half_A41': (half, 'temp', 'plugin', False),
                     **{f'only_{m}': ({m: 1.}, 'temp', 'plugin', False) for m in AUG}})


def fit_cal(y, p, mode):
    """Return (slope, bias) on the logit; temperature mode has bias 0."""
    if mode == 'temp':
        return 1 / A.fit_temperature(y, p)[0], 0.
    z = A.safe_logit(p)
    def nll(v):
        t = v[0] * z + v[1]; e = A.sigmoid(t) - y
        return np.mean(np.logaddexp(0, t) - y * t), np.array([np.mean(e * z), np.mean(e)])
    return tuple(minimize(nll, [1., 0.], jac=True, method='BFGS').x)


def threshold(y, s, rule):
    return {'plugin': lambda: A.calibrate_plugin_ef1(s, y), 'raw201': lambda: A.calibrate_raw201(y, s), 'plateau99': lambda: A.calibrate_plateau99(y, s)}[rule]()[0]


def smooth3(s):
    return np.convolve(np.pad(s, 1, mode='edge'), np.ones(3) / 3, 'valid')


def seed_mean(d, model, n, nights):
    z = [np.load(d / f'{model}_s{s}.npz') for s in range(n)]
    return {r: np.mean([a[str(r)] for a in z], 0).astype(np.float64) for r in nights}


def score_night(bank, cal, weights, mode, smooth, r):
    s = sum(w * A.sigmoid(cal[m, mode][0] * A.safe_logit(bank[m][r]) + cal[m, mode][1]) for m, w in weights.items())
    return smooth3(s) if smooth else s


def fold_jobs(proto, models, n, Y):
    """Yield (validation night list, calibration nights, bank by model). CV10 calibrates on the other nights' out-of-fold scores."""
    if proto == 'cv10':
        oof = {m: {r: seed_mean(models / f'cv10_fold{r}', m, n, [r])[r] for r in NIGHTS} for m in OLD + NEW}
        for r in NIGHTS:
            yield [r], [q for q in NIGHTS if q != r], oof
        return
    for fold in A.load_protocol(proto)[0]['folds']:
        c, t15, t515 = A.load_fold_banks(proto, fold, Y)
        nights = fold['calibration'] + fold['validation']
        bank = {'gru_c': c['gru'], 'unet_c': c['unet'], 'tcn_o15': t15, 'tcn_o5_15': t515}
        bank.update({m: seed_mean(models / f"{proto}_fold{fold['fold']}", m, n, nights) for m in NEW})
        yield fold['validation'], fold['calibration'], bank


def evaluate(proto, models, n, Y, stages):
    pred, score, thr = ({v: {} for v in VARIANTS} for _ in range(3))
    for val, cal_n, bank in fold_jobs(proto, models, n, Y):
        cy = np.concatenate([Y[r] for r in cal_n])
        cal = {(m, k): fit_cal(cy, np.concatenate([bank[m][r] for r in cal_n]), k) for m in OLD + NEW for k in ('temp', 'platt')}
        for v, (w, mode, rule, sm) in VARIANTS.items():
            s = {r: score_night(bank, cal, w, mode, sm, r) for r in [*cal_n, *val]}
            # 'self': label-free plug-in threshold from the scored nights' own calibrated probabilities
            t = (A.calibrate_plugin_ef1(np.concatenate([s[r] for r in val]), np.concatenate([Y[r] for r in val]))[0] if rule == 'self'
                 else threshold(cy, np.concatenate([s[r] for r in cal_n]), rule))
            for r in val:
                awake = stages[r] == A.WAKE_IDX
                score[v][r], pred[v][r], thr[v][r] = np.where(awake, 0, s[r]), ((s[r] >= t) & ~awake).astype(np.int8), t
    y = np.concatenate([Y[r] for r in NIGHTS]); assert len(y) == 281520
    out = {}
    for v in VARIANTS:
        p, s = (np.concatenate([d[v][r] for r in NIGHTS]) for d in (pred, score))
        ev = [p_[a:b].any() for r in NIGHTS for p_ in [pred[v][r]] for a, b in A.runs(Y[r]) if b - a <= 5]
        out[v] = dict(A.metrics(y, p, s), per_night={r: float(f1_score(Y[r], pred[v][r])) for r in NIGHTS},
                      per_night_ap={r: float(average_precision_score(Y[r], score[v][r])) for r in NIGHTS},
                      thresholds={r: thr[v][r] for r in NIGHTS}, short_missed=f'{len(ev) - sum(ev)}/{len(ev)}')
    return out, pred, score


def main():
    a = argparse.ArgumentParser(); a.add_argument('models', type=Path); a.add_argument('--seeds', type=int, default=5)
    a.add_argument('--protocols', default='v1,lono,cv10')
    a.add_argument('--a42', action='store_true'); a.add_argument('--a43', action='store_true'); a = a.parse_args()
    tag, primary = ('_42', 'A42_all') if a.a42 else ('_43', 'A43_aug') if a.a43 else ('', 'A41_all')
    if a.a42:
        enable42()
    if a.a43:
        enable43()
    t0 = time.time()
    Y, stages = {r: A.load_y(r) for r in NIGHTS}, {r: A.load_stages(r) for r in NIGHTS}
    res = dict(seeds=a.seeds, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), protocols={})
    out_p = ROOT / 'artifacts/more_doctors/preds'; out_p.mkdir(parents=True, exist_ok=True)
    for proto in a.protocols.split(','):
        r, pred, score = evaluate(proto, a.models, a.seeds, Y, stages)
        res['protocols'][proto] = r
        np.savez_compressed(out_p / f'{proto}{tag}.npz', **{f'{k}|{v}|{n}': d[v][n] for k, d in (('pred', pred), ('score', score)) for v in VARIANTS for n in NIGHTS})
        c = r[CONTROL]
        print(f'\n{proto}: F1 P R AP | nights better, worst vs control | short missed')
        for v, m in r.items():
            d = [m['per_night'][n] - c['per_night'][n] for n in NIGHTS]
            m['nights_better'], m['worst_night_delta'] = sum(x > 1e-12 for x in d), min(d)
            print(f"{v:34s} {m['f1']:.5f} {m['precision']:.4f} {m['recall']:.4f} {m['average_precision']:.5f} | {m['nights_better']:2d} {min(d):+.4f} | {m['short_missed']}")
    if a.protocols.startswith('v1,lono'):
        for proto, f, ap in (('v1', .78565, .87175), ('lono', .79669, .89590)):  # published Approach 40 control
            m = res['protocols'][proto][CONTROL]
            assert abs(m['f1'] - f) < 6e-6 and abs(m['average_precision'] - ap) < 6e-6, (proto, m['f1'], m['average_precision'])
        g = {p: (res['protocols'][p][primary], res['protocols'][p][CONTROL]) for p in ('v1', 'lono')}
        l, lc = g['lono']
        res['primary_gate_passed'] = bool(l['f1'] - lc['f1'] >= .005 and g['v1'][0]['f1'] >= g['v1'][1]['f1'] and l['average_precision'] > lc['average_precision']
                                          and l['nights_better'] >= 6 and l['worst_night_delta'] >= -.02)
        print('primary gate passed:', res['primary_gate_passed'])
    res['runtime_seconds'] = round(time.time() - t0, 1)
    name = f'summary{tag}.json' if a.seeds == 5 else f'summary{tag}_s{a.seeds}.json'
    (ROOT / 'reports/more_doctors' / name).write_text(json.dumps(res, indent=1))
    print(res['runtime_seconds'], 's')


if __name__ == '__main__':
    main()
