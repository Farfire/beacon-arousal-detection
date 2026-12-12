"""Local validation of the Kaggle candidate set (approach 31, 2026-12-12). Calibration-only epochs and thresholds.

Usage: python fullnight_candidates.py CACHE_DIR
Neural parts use the fixed configs in final_configs.json; trees come from the saved per-fold tree scores.
"""
import sys, json
from pathlib import Path
import numpy as np
from fullnight_common import load_protocol
from fullnight_analyze import evaluate, select, cal_score, blend

C = Path(sys.argv[1]); FU = C / 'followup'
CFG = json.loads((Path(__file__).resolve().parents[1] / 'reports/fullnight_neural/final_configs.json').read_text())['chosen']


def neural(proto, f, sfx, seeds):
    parts = []
    for c in CFG.values():
        arrs = [np.load(FU / 'neural' / f'{proto}_fold{f["fold"]}' / f'{c}{sfx}_s{s}.npz') for s in seeds]
        bank = {}
        for k in arrs[0].files:
            e, r = map(int, k[1:].split('_')); bank.setdefault(e, {})[r] = np.mean([a[k] for a in arrs], 0)
        parts.append(select(f, {e: p for e, p in bank.items()})[0])
    return blend(parts, (1, 1, 1))


def tree(d, m, proto, f):
    z = np.load(C / d / f"trees_{proto}_fold{f['fold']}.npz")
    return {r: z[f'{m}_{r}'] for r in f['calibration'] + f['validation']}


CANDS = {
    'A_uploaded_champion_plus_neural': lambda p, f: blend([tree('trees', 'champion', p, f), neural(p, f, '', range(5))], (.5, .5)),
    'B_hgb_plus_neural': lambda p, f: blend([tree('trees', 'hgb', p, f), neural(p, f, '', range(5))], (.5, .5)),
    'C_neural_only': lambda p, f: neural(p, f, '', range(5)),
    'D_hgb_plus_neural_e64': lambda p, f: blend([tree('trees', 'hgb', p, f), neural(p, f, '_E64', range(2))], (.5, .5)),
    'E_hgb_alone_public_champion_recipe': lambda p, f: tree('trees', 'hgb', p, f),
    'F_allfit_champion_plus_neural': lambda p, f: blend([tree('trees_allfit', 'champion', p, f), neural(p, f, '', range(5))], (.5, .5)),
}
out = {}
for proto in ('v1', 'lono'):
    cfg, _ = load_protocol(proto); folds = cfg['folds']; out[proto] = {}
    base = None
    for name, fn in CANDS.items():
        ch = {}
        for f in folds:
            s = fn(proto, f); ch[f['fold']] = (s, cal_score(f, s)[0], 'fixed')
        r = evaluate(name, folds, ch)[0]; out[proto][name] = r
        base = base or r['per_night']
        p = r['pooled']; w = sum(r['per_night'][k]['f1'] > base[k]['f1'] for k in base)
        print(f"{proto:4s} {name:38s} F1 {p['f1']:.4f} P {p['precision']:.4f} R {p['recall']:.4f} AP {p['average_precision']:.4f} nights>A {w}")
(C / 'candidates_summary.json').write_text(json.dumps(out, indent=1))
