"""Follow-up checks for approach 31 (2026-12-12), scored on the same protocols with calibration-only choices.

Usage: python fullnight_followup.py FOLLOWUP_DIR MAIN_CACHE_DIR
  A. Exact submitted recipe: fixed configs (final_configs.json), 5 seeds, epoch on calibration, equal neural average, 0.5 tree champion.
  B. Same configs, 2 seeds (reference) and a 64-epoch schedule (2 seeds, checkpoints 16/32/48/64).
  C. Tree champion fitted on every fit second (matches the LONO neural data budget) alone and blended.
"""
import sys, json
from pathlib import Path
import numpy as np
from fullnight_common import load_protocol
from fullnight_analyze import evaluate, select, cal_score, blend

fu, main = Path(sys.argv[1]), Path(sys.argv[2])
CFG = json.loads((Path(__file__).resolve().parents[1] / 'reports/fullnight_neural/final_configs.json').read_text())['chosen']


def bank(proto, fold, cfg, seeds):
    arrs = [np.load(fu / 'neural' / f'{proto}_fold{fold}' / f'{cfg}_s{s}.npz') for s in seeds]
    out = {}
    for k in arrs[0].files:
        e, r = map(int, k[1:].split('_')); out.setdefault(e, {})[r] = np.mean([a[k] for a in arrs], 0)
    return out


def tree(dirname, proto, f):
    z = np.load(main / dirname / f"trees_{proto}_fold{f['fold']}.npz")
    return {r: z[f'champion_{r}'] for r in f['calibration'] + f['validation']}


summary = {}
for proto in ('v1', 'lono'):
    cfg, _ = load_protocol(proto); folds = cfg['folds']; res = {}
    variants = {'R32_5seeds': ('', range(5)), 'R32_2seeds': ('', range(2)), 'R64_2seeds': ('_E64', range(2))}
    for vname, (sfx, seeds) in variants.items():
        try:
            sel = {m: {f['fold']: select(f, {f'e{e}': p for e, p in bank(proto, f['fold'], c + sfx, seeds).items()}) for f in folds} for m, c in CFG.items()}
        except FileNotFoundError as err:
            res[vname] = dict(status=f'missing: {err}'); continue
        for m in CFG:
            res[f'{vname}_{m}'] = evaluate(m, folds, sel[m])[0]
        eq = {f['fold']: blend([sel[m][f['fold']][0] for m in CFG], (1, 1, 1)) for f in folds}
        res[f'{vname}_neural_equal'] = evaluate('n', folds, {k: (v, cal_score(f, v)[0], 'equal') for f, (k, v) in zip(folds, eq.items())})[0]
        for tdir in ('trees', 'trees_allfit'):
            if not (main / tdir / f'trees_{proto}_fold0.npz').exists():
                continue
            tn = {f['fold']: blend([tree(tdir, proto, f), eq[f['fold']]], (.5, .5)) for f in folds}
            res[f'{vname}_{tdir}_plus_neural'] = evaluate('t', folds, {k: (v, cal_score(f, v)[0], 'tree .5') for f, (k, v) in zip(folds, tn.items())})[0]
    for tdir in ('trees', 'trees_allfit'):
        if (main / tdir / f'trees_{proto}_fold0.npz').exists():
            ts = {f['fold']: tree(tdir, proto, f) for f in folds}
            res[f'{tdir}_champion'] = evaluate('c', folds, {k: (v, cal_score(f, v)[0], 'fixed') for f, (k, v) in zip(folds, ts.items())})[0]
    summary[proto] = res
    base = res.get('trees_champion', {}).get('per_night', {})
    print(f'\n== {proto}')
    for n, r in sorted(res.items(), key=lambda kv: -kv[1].get('pooled', {}).get('f1', 0)):
        if 'pooled' not in r:
            print(n, r['status']); continue
        p = r['pooled']; wins = sum(r['per_night'][k]['f1'] > base[k]['f1'] for k in base) if base else '-'
        print(f"{n:42s} F1 {p['f1']:.4f} P {p['precision']:.4f} R {p['recall']:.4f} AP {p['average_precision']:.4f} nights>champion {wins}")
(fu / 'followup_summary.json').write_text(json.dumps(summary, indent=1))
