"""Approach 44, step 3: combine the second pass with the first and score it. Usage: boundary_eval.py BASE_DIR RUN_DIR [--seeds 5] [--protocols v1,lono,cv10]"""
import calib_stabilization_eval as A
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, f1_score

NEAR = 8
ALL = ('tcn_ft', 'gru_ft')
# name: (arms, pass index, how)
VARIANTS = {'first_pass': (ALL, 0, 'none'), 'local_only': (ALL, 0, 'local'), 'soft_all_p1': (ALL, 0, 'soft'), 'soft_all_p2': (ALL, 1, 'soft'),
            'soft_tcn_ft': (('tcn_ft',), 0, 'soft'), 'soft_gru_ft': (('gru_ft',), 0, 'soft'), 'soft_tcn_scratch': (('tcn_scratch',), 0, 'soft'),
            'soft_all_plus_scratch': (ALL + ('tcn_scratch',), 0, 'soft'), 'hard_all_p1': (ALL, 0, 'hard'), 'hard_all_p2': (ALL, 1, 'hard')}
VARIANTS.update({'mix_all_p1': (ALL, 0, 'mix'), 'mix_all_p2': (ALL, 1, 'mix'), 'mix_tcn_ft': (('tcn_ft',), 0, 'mix'), 'mix_gru_ft': (('gru_ft',), 0, 'mix'),
                 'mix_tcn_scratch': (('tcn_scratch',), 0, 'mix'), 'mix_all_plus_scratch': (ALL + ('tcn_scratch',), 0, 'mix'), 'mixlogit_all_p1': (ALL, 0, 'mixlogit')})
PRIMARY = 'mix_all_p1'


def load(files, key):
    """Mean start/end distributions over seeds and folds: {arm: P x 2 x 2 x L}, crop starts."""
    z = [np.load(f) for f in files]
    return {a: np.mean([d[f'{a}|{key}'].astype(np.float64) for d in z], 0) for a in ALL + ('tcn_scratch',)}, z[0][f'at|{key}']


def mix(z, q, near, peak, how):
    """No fitted number: average the first pass with (peak first-pass probability of the event) x (second-pass probability of being inside it)."""
    s = A.sigmoid(z); two = np.where(near, peak * q, s)
    return A.safe_logit((s + two) / 2) if how == 'mix' else np.where(near, (z + lo(two)) / 2, z)


def second_pass(dist, at, props, n, arms, k):
    """Per-second P(inside the corrected event), which seconds lie near a proposal, and the most likely corrected events."""
    q, own, hard, idx = np.zeros(n), np.full(n, np.inf), [], np.zeros(n, int)
    if not len(props):
        return q, own <= NEAR, hard, idx
    d = np.mean([dist[a][:, k] for a in arms], 0); d = d / d.sum(-1, keepdims=True)
    ins = np.cumsum(d[:, 0], 1) * np.cumsum(d[:, 1][:, ::-1], 1)[:, ::-1]
    for j, ((a, b), c, p, e) in enumerate(zip(props, at, ins, d)):
        t = np.arange(max(0, a - NEAR), min(n, b + NEAR)); gap = np.maximum(np.maximum(a - t, t - b + 1), 0)
        win = gap < own[t]; own[t[win]] = gap[win]; q[t[win]] = p[t[win] - c]; idx[t[win]] = j  # a second belongs to its nearest proposal
        s = int(e[0].argmax()); hard.append((max(0, s + c), min(n, max(int(e[1].argmax()), s) + c + 1)))
    return q, own <= NEAR, hard, idx


def fit_blend(z, q, y, soft):
    """Logistic fit of y on (first-pass log-odds, second-pass log-odds, 1); lightly held to (1, 0, 0)."""
    X = np.column_stack([z, q if soft else 0 * q, np.ones(len(z))]); w0 = np.array([1., 0, 0])
    def nll(w):
        t = X @ w; return np.logaddexp(0, t).sum() - y @ t + .5 * ((w - w0) ** 2).sum(), X.T @ (A.sigmoid(t) - y) + (w - w0)
    return minimize(nll, w0, jac=True, method='BFGS').x


def lo(p):
    return A.safe_logit(np.clip(p, 1e-3, 1 - 1e-3))


def blend(z, q, near, w):
    out = z.copy(); out[near] = w[0] * z[near] + w[1] * lo(q[near]) + w[2]
    return out


def edge_errors(y, p):
    """Absolute start and end error in seconds for labelled events matched to the prediction run that overlaps them most."""
    P, s, e = A.runs(p.astype(np.int8)), [], []
    for a, b in A.runs(y):
        m = [(min(b, d) - max(a, c), c, d) for c, d in P if c < b and d > a]
        if m:
            _, c, d = max(m); s.append(abs(c - a)); e.append(abs(d - b))
    return s, e


def folds(proto):
    if proto == 'cv10':
        return [dict(fold=r, calibration=[q for q in A.NIGHTS if q != r], validation=[r]) for r in A.NIGHTS]
    return A.load_protocol(proto)[0]['folds']


def evaluate(proto, base, run, seeds, Y, st):
    B, props = np.load(base / f'base_{proto}.npz'), json.loads((base / 'proposals.json').read_text())
    pred, score, info = ({v: {} for v in VARIANTS} for _ in range(3)); cache = {}
    def night(f, r):
        k = r if proto == 'cv10' else f  # CV10: every night uses the corrector that never saw it
        if (k, r) not in cache:
            cache[k, r] = (*load([run / f'{proto}_fold{k}/s{s}.npz' for s in range(seeds)], r), props[f'{proto}|{k}|{r}'])
        return cache[k, r]
    for f in folds(proto):
        k, cal, val = f['fold'], f['calibration'], f['validation']; z = {r: B[f'{k}|{r}'].astype(np.float64) for r in [*cal, *val]}
        cy = np.concatenate([Y[r] for r in cal])
        for v, (arms, p, how) in VARIANTS.items():
            sp = {r: second_pass(*night(k, r), len(Y[r]), arms, p) for r in z}; w = None
            if how in ('soft', 'local'):
                w = fit_blend(*(np.concatenate(c) for c in zip(*[(z[r][sp[r][1]], lo(sp[r][0][sp[r][1]]), Y[r][sp[r][1]]) for r in cal])), how == 'soft')
                s = {r: blend(z[r], sp[r][0], sp[r][1], w) for r in z}
            elif how.startswith('mix'):
                s = {}
                for r in z:
                    pr = props[f"{proto}|{r if proto == 'cv10' else k}|{r}"]; pk = np.array([A.sigmoid(z[r][a:b]).max() for a, b in pr] or [0.])
                    s[r] = mix(z[r], sp[r][0], sp[r][1], pk[sp[r][3]], how)
            else:
                s = z
            t = float(B[f'{k}|thr']) if how in ('none', 'hard') else A.calibrate_plugin_ef1(np.concatenate([A.sigmoid(s[r]) for r in cal]), cy)[0]
            for r in val:
                h = np.zeros(len(Y[r]), bool)
                for a, b in sp[r][2]:
                    h[a:b] = True
                aw = st[r] == A.WAKE_IDX
                pred[v][r] = (h if how == 'hard' else A.sigmoid(s[r]) >= t) & ~aw; score[v][r] = np.where(aw, 0, A.sigmoid(s[r]))
                info[v][r] = dict(threshold=t, blend=None if w is None else w.tolist())
    y = np.concatenate([Y[r] for r in A.NIGHTS]); assert len(y) == 281520
    out = {}
    for v in VARIANTS:
        m = A.metrics(y, np.concatenate([pred[v][r] for r in A.NIGHTS]).astype(np.int8), np.concatenate([score[v][r] for r in A.NIGHTS]))
        er = [edge_errors(Y[r], pred[v][r]) for r in A.NIGHTS]; s, e = (np.concatenate([x[i] for x in er]) for i in (0, 1))
        out[v] = dict(m, per_night={r: float(f1_score(Y[r], pred[v][r])) for r in A.NIGHTS}, start_mae=float(s.mean()), end_mae=float(e.mean()), start_exact=float((s == 0).mean()),
                      end_exact=float((e == 0).mean()), matched=len(s), fits=info[v])
        d = [out[v]['per_night'][r] - out['first_pass']['per_night'][r] for r in A.NIGHTS]; out[v].update(nights_better=int(sum(x > 1e-12 for x in d)), worst_night_delta=min(d))
    return out, pred


def main():
    a = argparse.ArgumentParser(); a.add_argument('base', type=Path); a.add_argument('run', type=Path); a.add_argument('--seeds', type=int, default=5)
    a.add_argument('--protocols', default='v1,lono,cv10'); a = a.parse_args()
    Y = {r: A.load_y(r) for r in A.NIGHTS}; st = {r: A.load_stages(r) for r in A.NIGHTS}
    for proto in a.protocols.split(','):
        res, pred = evaluate(proto, a.base, a.run, a.seeds, Y, st)
        print(f'\n{proto}: F1 P R AP | better, worst | start / end error s (exact share)')
        for v, m in res.items():
            print(f"{v:22s} {m['f1']:.5f} {m['precision']:.4f} {m['recall']:.4f} {m['average_precision']:.5f} | {m['nights_better']:2d} {m['worst_night_delta']:+.4f} | "
                  f"{m['start_mae']:.2f} ({m['start_exact']:.2f}) / {m['end_mae']:.2f} ({m['end_exact']:.2f}) n={m['matched']}", flush=True)
        (A.ROOT / f"reports/boundary_refiner/summary_{proto}{'' if a.seeds == 5 else f'_s{a.seeds}'}.json").write_text(json.dumps(res, indent=1))
        np.savez_compressed(a.base / f'pred_{proto}.npz', **{f'{v}|{r}': pred[v][r] for v in VARIANTS for r in A.NIGHTS})


if __name__ == '__main__':
    main()
