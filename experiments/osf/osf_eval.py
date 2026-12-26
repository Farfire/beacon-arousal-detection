"""Score Approach 45. Usage: osf_eval.py BASE_MODELS OSF_MODELS PROTO [--seeds 5] [--members a,b]. Writes reports/osf_pretrained/summary_{proto}_s{n}.json"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calib_stabilization_eval as A
import doctors_eval as D
import argparse
import json
import numpy as np
from sklearn.metrics import average_precision_score, f1_score

OSF = ['osf_frozen_tcn', 'osf_frozen_fuse', 'osf_ft_tcn', 'osf_ft_fuse']
D.enable43()


def exact(s):
    """Expected-F1 threshold over every score instead of the shared 201-step grid."""
    s = np.sort(s)[::-1]
    return s[np.argmax(2 * np.cumsum(s) / (np.arange(1, len(s) + 1) + s.sum()))]


def main():
    p = argparse.ArgumentParser(); p.add_argument('base', type=Path); p.add_argument('osf', type=Path); p.add_argument('proto')
    p.add_argument('--seeds', type=int, default=5); p.add_argument('--members', default=','.join(OSF)); p.add_argument('--a47', type=Path, help='Hypnos models: score Approach 47 against the frozen OSF mix')
    p.add_argument('--a48', type=Path, help='osf4 models: score Approach 48 against the Approach 45 mix'); a = p.parse_args()
    mem = [m for m in a.members.split(',') if m]
    mixes = {'reference': dict(D.PLUS43)}
    share = lambda ms, q: {**{m: w * (1 - q) for m, w in D.PLUS43.items()}, **{m: q / len(ms) for m in ms}}
    if mem:
        mixes.update({'A45_mix': share(mem, .25), 'A45_half': share(mem, .5), 'osf_only': {m: 1 / len(mem) for m in mem}})
        for m in mem:
            mixes[f'only_{m}'] = {m: 1.}; mixes[f'plus_{m}'] = share([m], .25)
    if a.a47:
        o, h = OSF[:2], ['hyp_frozen_tcn', 'hyp_frozen_fuse']; mem = o + h
        mixes = {'reference': share(o, .25), 'A43_plus': dict(D.PLUS43), 'A47_mix': share(o + h, .25), 'A47_half': share(o + h, .5), 'plus_hyp': share(h, .25),
                 'hyp_only': {m: .5 for m in h}, 'osf_only': {m: .5 for m in o}, 'pretrained_only': {m: .25 for m in o + h}}
    if a.a48:
        n = 'osf4_ft_fuse'; mem = OSF + [n, 'osf4_frozen_fuse']
        mixes = {'reference': share(OSF, .25), 'A48_mix': {**share(OSF, .25), **{m: .125 / 4 for m in OSF}, n: .125}, 'only_osf_ft_fuse': {'osf_ft_fuse': 1.}, f'only_{n}': {n: 1.},
                 'only_osf_frozen_fuse': {'osf_frozen_fuse': 1.}, 'only_osf4_frozen_fuse': {'osf4_frozen_fuse': 1.}}
    where = lambda m: a.a47 if m.startswith('hyp') else a.a48 if m.startswith('osf4') else a.osf
    Y, st = {r: A.load_y(r) for r in A.NIGHTS}, {r: A.load_stages(r) for r in A.NIGHTS}
    folds = {} if a.proto == 'cv10' else {f['validation'][0]: f for f in A.load_protocol(a.proto)[0]['folds']}
    oof = {m: {r: D.seed_mean(where(m) / f'cv10_fold{r}', m, a.seeds, [r])[r] for r in A.NIGHTS} for m in mem} if a.proto == 'cv10' else None
    P, S, TH = {}, {}, {}
    for val, cal_n, bank in D.fold_jobs(a.proto, a.base, 5, Y):
        nights = [*cal_n, *val]
        bank = {**bank, **(oof or {m: D.seed_mean(where(m) / f"{a.proto}_fold{folds[val[0]]['fold']}", m, a.seeds, nights) for m in mem})}
        yf = np.concatenate([Y[r] for r in (folds[val[0]]['fit'] if folds else cal_n)]); lpw = .5 * np.log((yf == 0).sum() / yf.sum())
        cy = np.concatenate([Y[r] for r in cal_n]); z = {'prior': {}, 'prior+temp': {}}
        for m in bank:
            q = {r: A.safe_logit(bank[m][r]) - lpw for r in nights}
            t = D.fit_cal(cy, A.sigmoid(np.concatenate([q[r] for r in cal_n])), 'temp')[0]
            z['prior'][m] = q; z['prior+temp'][m] = {r: v * t for r, v in q.items()}
        for k, w in mixes.items():
            for how, mode, ens in (('logit', 'prior+temp', 0), ('prob', 'prior', 1), ('exact', 'prior+temp', 0)):
                s = {r: (sum(c * A.sigmoid(z[mode][m][r]) for m, c in w.items()) if ens else A.sigmoid(sum(c * z[mode][m][r] for m, c in w.items()))) for r in nights}
                cs = np.concatenate([s[r] for r in cal_n]); t = exact(cs) if how == 'exact' else A.calibrate_plugin_ef1(cs, cy)[0]
                for r in val:
                    aw = st[r] == A.WAKE_IDX; key = f'{k}|{how}'
                    P.setdefault(key, {})[r] = (s[r] >= t) & ~aw; S.setdefault(key, {})[r] = np.where(aw, 0, s[r]); TH.setdefault(key, {})[r] = float(t)
    y = np.concatenate([Y[r] for r in A.NIGHTS]); out = {}
    for k in P:
        n = [f1_score(Y[r], P[k][r]) for r in A.NIGHTS]; ref = out.get('reference|' + k.split('|')[1], {'per_night': n})['per_night']
        d = np.subtract(n, ref); pr = np.concatenate([P[k][r] for r in A.NIGHTS])
        out[k] = dict(f1=f1_score(y, pr), ap=average_precision_score(y, np.concatenate([S[k][r] for r in A.NIGHTS])), precision=float(y[pr].mean()), recall=float(pr[y == 1].mean()),
                      nights_better=int((d > 1e-12).sum()), worst=float(d.min()), per_night=n, thresholds=TH[k])
        print(f"{a.proto} {k:30s} F1 {out[k]['f1']:.5f} AP {out[k]['ap']:.5f} P {out[k]['precision']:.4f} R {out[k]['recall']:.4f} | better {out[k]['nights_better']} worst {d.min():+.4f}")
    if mem:
        (A.ROOT / ('reports/osf_pretrained/summary_' + ('a47_' if a.a47 else 'a48_' if a.a48 else '') + f'{a.proto}_s{a.seeds}.json')).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
