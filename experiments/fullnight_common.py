"""Shared data, normalization and metric code for the full-night neural campaign (approach 31)."""
from pathlib import Path
import hashlib, json, os
import numpy as np
from scipy.special import ndtri
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT.parent.parent if ROOT.parent.name == '.worktrees' else ROOT
RAW = MAIN / 'beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data'
DATA = Path(os.environ.get('BEACON_DATA', MAIN / 'reports/supervised/cache'))
NIGHTS = range(10)
NORMS = ('fitscaler', 'robust', 'zscore', 'rankgauss')


def load_protocol(name):
    path = ROOT / 'configs' / ('cv.json' if name == 'v1' else 'lono_v1.json')
    return json.loads(path.read_text()), hashlib.sha256(path.read_bytes()).hexdigest()


def load_enriched(r):
    """126 columns: 12 channels x (4 amplitude + 6 relative band powers), then 6 stage one-hots."""
    for p in (DATA / f'enriched_v1_{r}.npy', DATA / f'enriched_v1_{r}_0.npy'):
        if p.exists():
            x = np.load(p)
            assert x.shape[1] == 126 and np.isfinite(x).all()
            return x.astype(np.float32)
    raise FileNotFoundError(r)


def load_y(r):
    p = DATA / f'target_{r}.npy'
    return np.load(p if p.exists() else RAW / f'target_{r}.npy').astype(np.int8)


def normalize_night(x, method):
    """Label-free normalization of the 120 measurement columns of ONE night.

    robust/zscore/rankgauss use statistics of the whole night they are applied to, including
    the held-out night's own unlabelled signals (past and future seconds). fitscaler returns the
    raw columns; it is standardized later with mean/std fitted on fit nights only.
    """
    m, s = x[:, :120].astype(np.float64), x[:, 120:]
    if method == 'fitscaler':
        out = m
    elif method == 'robust':
        lo, med, hi = np.quantile(m, [.25, .5, .75], axis=0)
        out = np.clip((m - med) / np.maximum(hi - lo, .05), -12, 12)
    elif method == 'zscore':
        out = np.clip((m - m.mean(0)) / np.maximum(m.std(0), 1e-3), -12, 12)
    elif method == 'rankgauss':
        ranks = m.argsort(0, kind='stable').argsort(0, kind='stable')
        out = ndtri((ranks + .5) / len(m))
    else:
        raise ValueError(method)
    return np.column_stack([out, s]).astype(np.float32)


def neural_inputs(method, fit_nights):
    x = {r: normalize_night(load_enriched(r), method) for r in NIGHTS}
    if method == 'fitscaler':
        stack = np.concatenate([x[r][:, :120] for r in fit_nights]).astype(np.float64)
        mu, sd = stack.mean(0), np.maximum(stack.std(0), 1e-6)
        for r in x:
            x[r][:, :120] = np.clip((x[r][:, :120] - mu) / sd, -12, 12)
    return x


def calibrate(y, score):
    """Shared 201-quantile grid, >= rule, max F1 (project convention)."""
    cands = np.unique(np.quantile(score, np.linspace(0, 1, 201)))
    order = np.argsort(score, kind='stable'); s = score[order]; cpos = np.concatenate([[0], np.cumsum(y[order])])
    first = np.searchsorted(s, cands, side='left')  # seconds with score >= t are s[first:]
    pp = len(s) - first; tp = cpos[-1] - cpos[first]; denom = pp + cpos[-1]
    f = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)  # identical to sklearn f1 with zero_division=0
    return float(cands[int(np.argmax(f))]), float(f.max())


def metrics(y, pred, score=None):
    out = dict(f1=float(f1_score(y, pred, zero_division=0)), precision=float(precision_score(y, pred, zero_division=0)),
               recall=float(recall_score(y, pred, zero_division=0)), seconds=int(len(y)), positive_seconds=int(y.sum()),
               predicted_positive_seconds=int(pred.sum()))
    if score is not None:
        out['average_precision'] = float(average_precision_score(y, score))
    return out


def v1_fit_sample(fold, seed, lengths):
    """Exact V1 sample: rng(seed).choice over concatenated fit-night seconds, as in beacon.evaluation."""
    total = sum(lengths[r] for r in fold['fit'])
    return np.random.default_rng(seed).choice(total, size=min(total, 60000), replace=False)
