"""How far can a public score (2 nights) sit from the private one (3 nights)? Uses local LONO scores only, never Kaggle.
Usage: public_private_sim.py SUMMARY_JSON MIX [MIX ...]   (summary written by osf/osf_eval.py)"""
import itertools
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import calib_stabilization_eval as A

d = json.loads(Path(sys.argv[1]).read_text()); npos = np.array([A.load_y(r).sum() for r in A.NIGHTS], float)
# Pooled F1 = sum(2TP) / sum(positives + predicted). Per-night predicted counts are not stored, so nights are weighted by their
# number of arousal seconds, which equals pooled F1 when predicted and true counts match (they differ by about 5% here).
pool = lambda f, k: float((f[list(k)] * npos[list(k)]).sum() / npos[list(k)].sum())
splits = [(p, q) for t in itertools.combinations(range(10), 5) for p in itertools.combinations(t, 2) for q in [tuple(sorted(set(t) - set(p)))]]
F = {k: np.array(d[k]['per_night']) for k in sys.argv[2:]}
print('arousal seconds per night', npos.astype(int).tolist(), '| splits', len(splits))
for k, f in F.items():
    g = np.array([pool(f, q) - pool(f, p) for p, q in splits])
    print(f"{k:22s} pooled {d[k]['f1']:.4f} approx {pool(f, range(10)):.4f} nights {np.round(f, 3).tolist()}")
    print(f"   private minus public: 5% {np.quantile(g, .05):+.3f}, median {np.median(g):+.3f}, 95% {np.quantile(g, .95):+.3f}, worst {g.min():+.3f}; public worse than private by >0.1: {(g < -.1).mean():.1%} of splits drop more than 0.1")
ks = list(F)
for a, b in itertools.combinations(ks, 2):
    pu = np.array([pool(F[b], p) - pool(F[a], p) for p, _ in splits]); pr = np.array([pool(F[b], q) - pool(F[a], q) for _, q in splits])
    print(f"{b} vs {a}: better on public in {(pu > 0).mean():.0%}, on private in {(pr > 0).mean():.0%}; the public winner loses on private in {(np.sign(pu) != np.sign(pr)).mean():.0%} of splits")
