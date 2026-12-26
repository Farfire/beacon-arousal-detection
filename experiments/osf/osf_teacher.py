"""Approach 46 teacher. Usage: osf_teacher.py DATA OUT MODELS_DIR... Uses no label of a calibration or validation night.
Per fold: mean log-odds of every model (seed-averaged, loss weight undone) on that fold's unlabelled nights."""
import collections
import json
import sys
from pathlib import Path
import numpy as np

SKIP = ('osf_scratch', 'gru_c', 'unet_c', 'tcn_o5_15')  # control, and older members without V1/LONO files here
data, out, dirs = Path(sys.argv[1]), Path(sys.argv[2]), [Path(d) for d in sys.argv[3:]]
out.mkdir(parents=True, exist_ok=True)
root = Path(__file__).resolve().parents[2] / 'configs'
for proto, c in (('v1', 'cv.json'), ('lono', 'lono_v1.json'), ('cv10', 'cv10_v1.json')):
    for fold in json.loads((root / c).read_text())['folds']:
        bank = collections.defaultdict(list)
        for d in dirs:
            for f in sorted((d / f"{proto}_fold{fold['fold']}").glob('*.json')):
                m = json.loads(f.read_text())
                if not m['model'].startswith(SKIP) and not m.get('pseudo'):
                    assert m['fold']['fit'] == fold['fit']; bank[m['model']].append((np.load(f.with_suffix('.npz')), np.log(m['pos_weight'])))
        nights = [*fold['calibration'], *fold['validation'], *range(10, 15)]
        lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        osf = [m for m in bank if m.startswith('osf')]; rest = [m for m in bank if m not in osf]; assert osf and rest
        z = {r: sum(.5 * np.mean([lg(np.mean([b[str(r)] for b, _ in bank[m]], 0)) - bank[m][0][1] for m in g], 0) for g in (osf, rest)) for r in nights}
        np.savez(out / f"{proto}_fold{fold['fold']}.npz", **{str(r): (1 / (1 + np.exp(-v))).astype(np.float32) for r, v in z.items()})
        print(proto, fold['fold'], {m: len(b) for m, b in bank.items()}, 'positive share', round(float(np.mean([(v > 0).mean() for v in z.values()])), 4), flush=True)
