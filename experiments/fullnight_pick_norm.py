"""Preregistered stage B normalization rule (PLAN.md): highest mean calibration-night F1 of the per-fold
calibration-selected (epoch) model, averaged over all LONO folds and the three models. Reads no held-out labels.

Usage: python fullnight_pick_norm.py RESULTS_DIR
"""
import sys, json
from pathlib import Path
import numpy as np
from fullnight_common import load_protocol, NORMS
from fullnight_analyze import neural_bank, cal_score

res = Path(sys.argv[1]); cfg, _ = load_protocol('lono'); bank, meta = neural_bank(res, 'lono', 10)
table = {}
for n in NORMS:
    vals = {}
    for m in ('gru', 'tcn', 'unet'):
        c = f'{m}_{n}_L1024_pwsqrt_d0.2'
        vals[m] = [max(cal_score(f, bank[f['fold']][c][e])[1] for e in bank[f['fold']][c]) for f in cfg['folds']]
    table[n] = dict(mean_cal_f1=float(np.mean([v for x in vals.values() for v in x])), per_model={m: float(np.mean(v)) for m, v in vals.items()})
best = max(table, key=lambda n: table[n]['mean_cal_f1'])
out = dict(rule='max mean calibration F1 over 10 LONO folds x 3 models (stage A config, epoch chosen on calibration)', table=table, chosen=best)
(res / 'norm_choice.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
