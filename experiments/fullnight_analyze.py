"""Score the full-night campaign: calibration-only selection, thresholds and ensembles; held-out metrics.

Usage: python fullnight_analyze.py RESULTS_DIR OUT_DIR
Every choice (threshold, checkpoint epoch, configuration, normalization, ensemble weight) is made per fold on that
fold's calibration nights only. Held-out labels are used only to compute the reported metrics.
"""
import sys, json, re, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd
from fullnight_common import load_y, load_protocol, calibrate, metrics, NIGHTS

Y = {r: load_y(r) for r in NIGHTS}
W3 = {'equal': (1, 1, 1), 'gru2': (2, 1, 1), 'tcn2': (1, 2, 1), 'unet2': (1, 1, 2)}
TREE_W = (.25, .5, .75)


def neural_bank(res, proto, nfold):
    """bank[fold][config][epoch] = {night: seed-averaged probability}; meta[config] = settings."""
    bank, meta = defaultdict(lambda: defaultdict(dict)), {}
    for f in range(nfold):
        d = res / 'neural' / f'{proto}_fold{f}'
        groups = defaultdict(list)
        for j in sorted(d.glob('*.json')) if d.exists() else []:
            groups[re.sub(r'_s\d+$', '', j.stem)].append(j)
        for cfg, files in groups.items():
            arrs = [np.load(j.with_suffix('.npz')) for j in files]
            meta[cfg] = json.loads(files[0].read_text()); meta[cfg]['n_seeds'] = len(files)
            for key in arrs[0].files:
                e, r = key[1:].split('_')
                bank[f][cfg][int(e)] = bank[f][cfg].get(int(e), {}); bank[f][cfg][int(e)][int(r)] = np.mean([a[key] for a in arrs], 0)
    return bank, meta


def cal_score(fold, s):
    cy = np.concatenate([Y[r] for r in fold['calibration']]); cs = np.concatenate([s[r] for r in fold['calibration']])
    return calibrate(cy, cs)  # (threshold, calibration F1)


def evaluate(name, folds, chosen, extra=None):
    """chosen[f] = (scores per night, threshold, note). Returns pooled/fold/night metrics."""
    rows, fres = [], []
    for fold in folds:
        s, t, note = chosen[fold['fold']]
        ys = np.concatenate([Y[r] for r in fold['validation']]); ss = np.concatenate([s[r] for r in fold['validation']])
        fres.append(dict(fold=fold['fold'], threshold=t, choice=note, **metrics(ys, (ss >= t).astype(int), ss)))
        for r in fold['validation']:
            rows.append(pd.DataFrame(dict(record=r, second=np.arange(len(Y[r])), fold=fold['fold'], target=Y[r], score=s[r], prediction=(s[r] >= t).astype(np.int8), threshold=t)))
    fr = pd.concat(rows, ignore_index=True)
    out = dict(name=name, pooled=metrics(fr.target.values, fr.prediction.values, fr.score.values), folds=fres,
               per_night={int(r): metrics(g.target.values, g.prediction.values, g.score.values) for r, g in fr.groupby('record')}, **(extra or {}))
    return out, fr


def select(fold, cands):
    """cands: {label: night->score}; pick max calibration F1 (ties: first)."""
    best = max(cands, key=lambda k: cal_score(fold, cands[k])[1])
    t, cf = cal_score(fold, cands[best])
    return cands[best], t, f'{best} (cal F1 {cf:.4f})'


def blend(parts, w):
    return {r: sum(wi * p[r] for wi, p in zip(w, parts)) / sum(w) for r in parts[0]}


def main():
    res, outd = Path(sys.argv[1]), Path(sys.argv[2]); outd.mkdir(parents=True, exist_ok=True)
    pred_dir = outd / 'predictions'; pred_dir.mkdir(exist_ok=True)
    summary = {}
    for proto in ('v1', 'lono'):
        cfg, sha = load_protocol(proto); folds = cfg['folds']
        if not (res / 'trees' / f'trees_{proto}_fold0.npz').exists():
            continue
        tb = {f['fold']: np.load(res / 'trees' / f"trees_{proto}_fold{f['fold']}.npz") for f in folds}
        tree = {m: {f['fold']: {r: tb[f['fold']][f'{m}_{r}'] for r in f['calibration'] + f['validation']} for f in folds} for m in ('hgb', 'catboost', 'champion')}
        bank, meta = neural_bank(res, proto, len(folds))
        results = {}

        def add(name, chosen, extra=None):
            r, fr = evaluate(name, folds, chosen, extra); results[name] = r
            fr.to_csv(pred_dir / f'{proto}_{name}.csv.gz', index=False)

        for m in tree:
            add(f'tree_{m}', {f['fold']: (tree[m][f['fold']], *cal_score(f, tree[m][f['fold']])[:1], 'fixed') for f in folds})
        complete = [f['fold'] for f in folds if bank.get(f['fold'])]
        if len(complete) == len(folds):
            cfgs = sorted(set.intersection(*[set(bank[f]) for f in complete]))
            # 1) every fixed configuration, epoch chosen on calibration (diagnostic, not a selected result)
            for c in cfgs:
                add(f'fixed_{c}', {f['fold']: select(f, {f'e{e}': bank[f['fold']][c][e] for e in bank[f['fold']][c]}) for f in folds},
                    dict(settings={k: meta[c][k] for k in ('model', 'norm', 'L', 'pos_weight', 'dropout', 'weight_decay', 'n_seeds')}))
            # 2) nested selection per model family (and per normalization) over config x epoch on calibration nights
            sel = {}
            for m in ('gru', 'tcn', 'unet'):
                for norm in sorted({meta[c]['norm'] for c in cfgs}) + ['any']:
                    pool = [c for c in cfgs if meta[c]['model'] == m and norm in ('any', meta[c]['norm'])]
                    if not pool:
                        continue
                    ch = {f['fold']: select(f, {f'{c}@e{e}': bank[f['fold']][c][e] for c in pool for e in bank[f['fold']][c]}) for f in folds}
                    add(f'selected_{m}_{norm}', ch); sel[(m, norm)] = ch
            # 3) ensembles of the selected models (pool 'any' = original code; pool = stage B normalization = primary)
            nc = res / 'norm_choice.json'
            for pool in ['any'] + ([json.loads(nc.read_text())['chosen']] if nc.exists() else []):
                if not all((m, pool) in sel for m in ('gru', 'tcn', 'unet')):
                    continue
                sfx = '' if pool == 'any' else f'_{pool}'
                parts = {f['fold']: [sel[(m, pool)][f['fold']][0] for m in ('gru', 'tcn', 'unet')] for f in folds}
                eq = {f['fold']: blend(parts[f['fold']], W3['equal']) for f in folds}
                add('neural_ens_equal' + sfx, {f['fold']: (eq[f['fold']], cal_score(f, eq[f['fold']])[0], 'equal') for f in folds})
                add('neural_ens_weighted' + sfx, {f['fold']: select(f, {k: blend(parts[f['fold']], w) for k, w in W3.items()}) for f in folds})
                tn = {f['fold']: blend([tree['champion'][f['fold']], eq[f['fold']]], (.5, .5)) for f in folds}
                add('champion_plus_neural_equal' + sfx, {f['fold']: (tn[f['fold']], cal_score(f, tn[f['fold']])[0], 'tree .5') for f in folds})
                add('champion_plus_neural_weighted' + sfx, {f['fold']: select(f, {f'tree {w}': blend([tree['champion'][f['fold']], eq[f['fold']]], (w, 1 - w)) for w in TREE_W}) for f in folds})
                for m in ('gru', 'tcn', 'unet'):  # tree + single neural model, for the "does each model add value" comparison
                    tm = {f['fold']: blend([tree['champion'][f['fold']], sel[(m, pool)][f['fold']][0]], (.5, .5)) for f in folds}
                    add(f'champion_plus_{m}{sfx}', {f['fold']: (tm[f['fold']], cal_score(f, tm[f['fold']])[0], 'tree .5') for f in folds})
        summary[proto] = dict(protocol_sha256=sha, folds_with_neural=complete, results=results)
    (outd / 'summary.json').write_text(json.dumps(summary, indent=1))
    for proto, s in summary.items():
        print(f'\n== {proto}')
        for n, r in sorted(s['results'].items(), key=lambda kv: -kv[1]['pooled']['f1']):
            p = r['pooled']; print(f"{n:55s} F1 {p['f1']:.4f} P {p['precision']:.4f} R {p['recall']:.4f} AP {p['average_precision']:.4f}")


if __name__ == '__main__':
    main()
