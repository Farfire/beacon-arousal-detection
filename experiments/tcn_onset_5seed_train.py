"""5-seed TCN-only onset-contrast training (Approach 39).

Trains dilated residual TCN (L=256, d=0.1) with exact Candidate C masked
BCEWithLogitsLoss(pos_weight=sqrt(neg/pos)) on two label-free per-night
rank-Gauss input representations:
  - onset15   (cin=246): [M_t, delta_15(M_t)] + stage_onehot_6 (seeds s2..s4; s0..s1 reused from Approach 38)
  - onset5_15 (cin=366): [M_t, delta_5(M_t), delta_15(M_t)] + stage_onehot_6 (seeds s0..s4)

Usage:
  .venv/bin/python experiments/tcn_onset_5seed_train.py [--smoke] [--variants onset15,onset5_15] [--protocols v1,lono]
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '2'

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.special import ndtri
from sklearn.metrics import average_precision_score

torch.set_num_threads(2)
DEV = 'cuda' if torch.cuda.is_available() else (
    'mps' if torch.backends.mps.is_available() and os.environ.get('BEACON_CPU') != '1' else 'cpu'
)

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT.parent.parent if ROOT.parent.name == '.worktrees' else ROOT
RAW = MAIN / 'beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data'
DATA = MAIN / 'reports/supervised/cache'
OUT_MODELS = ROOT / 'artifacts/tcn_onset_5seed/models'

NIGHTS = tuple(range(10))
CHECKPOINTS = (4, 8, 16, 32)
TOKENS_PER_BATCH = 16384
L_TCN = 256
DROPOUT = 0.1
WEIGHT_DECAY = 1e-2

VARIANT_CONFIGS = {
    'onset15': dict(windows=(15,), cin=246, default_seeds=(2, 3, 4)),
    'onset5_15': dict(windows=(5, 15), cin=366, default_seeds=(0, 1, 2, 3, 4)),
}


def load_protocol(name: str):
    path = ROOT / 'configs' / ('cv.json' if name == 'v1' else 'lono_v1.json')
    return json.loads(path.read_text()), hashlib.sha256(path.read_bytes()).hexdigest()


def load_enriched(r: int) -> np.ndarray:
    for p in (DATA / f'enriched_v1_{r}.npy', DATA / f'enriched_v1_{r}_0.npy'):
        if p.exists():
            x = np.load(p)
            assert x.shape[1] == 126 and np.isfinite(x).all()
            return x.astype(np.float32)
    raise FileNotFoundError(r)


def load_y(r: int) -> np.ndarray:
    p = DATA / f'target_{r}.npy'
    return np.load(p if p.exists() else RAW / f'target_{r}.npy').astype(np.int8)


def compute_onset_contrast(m: np.ndarray, win: int) -> np.ndarray:
    """Strictly causal exclusive past-`win` second onset contrast: M[t] - mean(M[max(0, t-win)..max(0, t-1)])."""
    m64 = m.astype(np.float64)
    padded = np.concatenate([np.repeat(m64[:1], win, axis=0), m64], axis=0)
    csum = np.concatenate([np.zeros((1, m64.shape[1]), dtype=np.float64), np.cumsum(padded, axis=0)], axis=0)
    past_mean = (csum[win:-1] - csum[:-win - 1]) / float(win)
    assert past_mean.shape == m64.shape
    return (m64 - past_mean).astype(np.float64)


def normalize_onset_rankgauss(x: np.ndarray, windows: tuple) -> np.ndarray:
    """Label-free per-night rank-Gauss of [120 raw measurements, causal onset deltas] + 6 stage one-hots."""
    m = x[:, :120].astype(np.float64)
    s = x[:, 120:]
    parts = [m] + [compute_onset_contrast(m, w) for w in windows]
    cont = np.concatenate(parts, axis=1)
    ranks = cont.argsort(0, kind='stable').argsort(0, kind='stable')
    out = ndtri((ranks + 0.5) / len(cont))
    res = np.column_stack([out, s]).astype(np.float32)
    expected_cin = 120 * (1 + len(windows)) + 6
    assert res.shape == (len(x), expected_cin) and np.isfinite(res).all()
    return res


def v1_fit_sample(fold: dict, seed: int, lengths: dict) -> np.ndarray:
    total = sum(lengths[r] for r in fold['fit'])
    return np.random.default_rng(seed).choice(total, size=min(total, 60000), replace=False)


class LN(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.n = nn.LayerNorm(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.n(x.transpose(1, 2)).transpose(1, 2)


class Block(nn.Module):
    def __init__(self, c: int, d: int, p: float):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv1d(c, c, 3, dilation=d, padding='same'), LN(c), nn.GELU(), nn.Dropout(p),
            nn.Conv1d(c, c, 3, dilation=d, padding='same'), LN(c), nn.GELU(), nn.Dropout(p),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.f(x)


class TCN(nn.Module):
    """Candidate C dilated residual TCN (receptive field ~ +-254 s)."""
    def __init__(self, cin: int, p: float, w: int = 64):
        super().__init__()
        self.inp = nn.Conv1d(cin, w, 1)
        self.blocks = nn.Sequential(*[Block(w, 2 ** i, p) for i in range(7)])
        self.out = nn.Conv1d(w, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.blocks(self.inp(x.transpose(1, 2)))).squeeze(1)


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray, L: int) -> np.ndarray:
    """Overlapping windows of length L, stride L/2, keep central L/2 (exact Approach 31)."""
    model.eval()
    T = len(x)
    q, s = L // 4, L // 2
    n = int(np.ceil(T / s))
    padded = np.concatenate([
        np.repeat(x[:1], q, 0),
        x,
        np.repeat(x[-1:], q + n * s - T + q, 0),
    ])
    xt = torch.from_numpy(padded).to(DEV)
    wins = torch.stack([xt[i * s:i * s + L] for i in range(n)])
    out = torch.cat([model(wins[i:i + 64]) for i in range(0, n, 64)])[:, q:q + s].reshape(-1)[:T]
    return torch.sigmoid(out.float()).cpu().numpy()


def bce_np(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def train_one(variant: str, seed_idx: int, proto: str, fold: dict, cfg: dict, proto_sha: str,
              x: dict, y: dict, mask: dict, out_dir: Path) -> dict:
    vcfg = VARIANT_CONFIGS[variant]
    cin = vcfg['cin']
    windows = vcfg['windows']
    L = L_TCN
    seed = 1000 * (cfg['seed'] + fold['fold']) + seed_idx
    run_name = f'tcn_{variant}_rankgauss_L{L}_bcepwsqrt_d{DROPOUT}_s{seed_idx}'
    json_path = out_dir / f'{run_name}.json'
    npz_path = out_dir / f'{run_name}.npz'
    if json_path.exists() and npz_path.exists():
        return json.loads(json_path.read_text())

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    fit = fold['fit']
    model = TCN(cin, DROPOUT).to(DEV)
    ym = np.concatenate([y[r][mask[r]] for r in fit])
    pos = float(ym.sum())
    neg = float(len(ym) - pos)
    pw = float(np.sqrt(neg / pos))

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=WEIGHT_DECAY)
    B = max(1, TOKENS_PER_BATCH // L)
    tokens = sum(len(y[r]) for r in fit)
    steps_per_epoch = max(1, tokens // (B * L))
    total_steps = steps_per_epoch * CHECKPOINTS[-1]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=total_steps, pct_start=0.1)

    gx = {r: torch.from_numpy(x[r]).to(DEV) for r in fit}
    gy = {r: torch.from_numpy(y[r].astype(np.float32)).to(DEV) for r in fit}
    gm = {r: torch.from_numpy(mask[r].astype(np.float32)).to(DEV) for r in fit}
    lens = np.array([len(y[r]) for r in fit])
    prob = lens / lens.sum()
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=DEV), reduction='none')

    log, preds, t0 = [], {}, time.time()
    for epoch in range(1, CHECKPOINTS[-1] + 1):
        model.train()
        losses = []
        for _ in range(steps_per_epoch):
            nights = rng.choice(len(fit), size=B, p=prob)
            starts = [int(rng.integers(0, lens[i] - L + 1)) for i in nights]
            xb = torch.stack([gx[fit[i]][s:s + L] for i, s in zip(nights, starts)])
            yb = torch.stack([gy[fit[i]][s:s + L] for i, s in zip(nights, starts)])
            mb = torch.stack([gm[fit[i]][s:s + L] for i, s in zip(nights, starts)])
            loss = (lossf(model(xb), yb) * mb).sum() / mb.sum().clamp(min=1.0)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(float(loss.item()))
        if epoch in CHECKPOINTS:
            fitp = np.concatenate([predict(model, x[r], L)[mask[r]] for r in fit])
            calp = {r: predict(model, x[r], L) for r in fold['calibration']}
            cy = np.concatenate([y[r] for r in fold['calibration']])
            cp = np.concatenate([calp[r] for r in fold['calibration']])
            for r in fold['validation']:
                preds[f'e{epoch}_{r}'] = predict(model, x[r], L)
            for r, v in calp.items():
                preds[f'e{epoch}_{r}'] = v
            vp = np.concatenate([preds[f'e{epoch}_{r}'] for r in fold['validation']])
            log.append(dict(
                epoch=epoch,
                train_loss_weighted=float(np.mean(losses)),
                fit_bce=bce_np(ym, fitp),
                cal_bce=bce_np(cy, cp),
                cal_ap=float(average_precision_score(cy, cp)),
                fit_ap=float(average_precision_score(ym, fitp)),
                sat_fit_gt99=float((fitp > 0.99).mean()),
                sat_cal_gt99=float((cp > 0.99).mean()),
                sat_heldout_gt99=float((vp > 0.99).mean()),
                mean_prob_cal=float(cp.mean()),
                elapsed=round(time.time() - t0, 1),
            ))

    np.savez_compressed(npz_path, **{k: v.astype(np.float32) for k, v in preds.items()})
    meta = dict(
        name=run_name,
        model='tcn',
        variant=variant,
        onset_windows_seconds=list(windows),
        cin=cin,
        norm='rankgauss',
        L=L,
        loss='BCEWithLogitsLoss(pos_weight=sqrt(neg/pos))',
        pos_weight_value=pw,
        dropout=DROPOUT,
        weight_decay=WEIGHT_DECAY,
        seed_idx=seed_idx,
        seed=seed,
        batch_size=B,
        steps_per_epoch=steps_per_epoch,
        total_steps=total_steps,
        params=sum(p.numel() for p in model.parameters()),
        fit_masked_seconds=int(ym.shape[0]),
        fit_masked_positives=int(ym.sum()),
        checkpoints=log,
        runtime_seconds=round(time.time() - t0, 1),
        protocol=proto,
        protocol_sha256=proto_sha,
        fold=fold,
        loss_mask='V1 60,000 sampled fit seconds' if proto == 'v1' else 'all fit seconds',
        optimizer='AdamW lr 1e-3 OneCycle (10% warm-up), grad-clip 1.0',
        tokens_per_batch=TOKENS_PER_BATCH,
        inference='overlapping windows of length L, stride L/2, central half kept; edge-replicated padding',
        versions=dict(
            python=platform.python_version(),
            torch=torch.__version__,
            numpy=np.__version__,
            device=torch.cuda.get_device_name() if DEV == 'cuda' else f'{DEV} {platform.machine()}',
        ),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    json_path.write_text(json.dumps(meta, indent=1))
    print(
        f"[{proto} f{fold['fold']}] {run_name}: {meta['runtime_seconds']}s | "
        f"cal_ap={log[-1]['cal_ap']:.5f} | mean_p={log[-1]['mean_prob_cal']:.4f}",
        flush=True,
    )
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true', help='Run only v1 fold 0 onset15 s2')
    ap.add_argument('--variants', default='onset15,onset5_15')
    ap.add_argument('--protocols', default='v1,lono')
    ap.add_argument('--seeds', default='', help='Override seeds comma-separated (optional)')
    args = ap.parse_args()

    print(f'Device: {DEV} | torch {torch.__version__} | threads={torch.get_num_threads()}', flush=True)
    raw_x = {r: load_enriched(r) for r in NIGHTS}
    y = {r: load_y(r) for r in NIGHTS}
    lengths = {r: len(y[r]) for r in NIGHTS}

    variants = ['onset15'] if args.smoke else args.variants.split(',')
    protocols = ['v1'] if args.smoke else args.protocols.split(',')

    t_all = time.time()
    n_runs = 0
    for variant in variants:
        vcfg = VARIANT_CONFIGS[variant]
        x = {r: normalize_onset_rankgauss(raw_x[r], vcfg['windows']) for r in NIGHTS}
        if args.smoke:
            seeds = [2]
        elif args.seeds:
            seeds = [int(s) for s in args.seeds.split(',')]
        else:
            seeds = list(vcfg['default_seeds'])
        print(f'=== Variant {variant} (windows={vcfg["windows"]}, cin={vcfg["cin"]}, seeds={seeds}) ===', flush=True)
        for proto in protocols:
            cfg, sha = load_protocol(proto)
            folds = [cfg['folds'][0]] if args.smoke else cfg['folds']
            for fold in folds:
                out_dir = OUT_MODELS / f"{proto}_fold{fold['fold']}"
                out_dir.mkdir(parents=True, exist_ok=True)
                mask = {r: np.ones(lengths[r], bool) for r in NIGHTS}
                if proto == 'v1':
                    idx = v1_fit_sample(fold, cfg['seed'] + fold['fold'], lengths)
                    offs = np.cumsum([0] + [lengths[r] for r in fold['fit']])
                    for i, r in enumerate(fold['fit']):
                        mask[r] = np.zeros(lengths[r], bool)
                        mask[r][idx[(idx >= offs[i]) & (idx < offs[i + 1])] - offs[i]] = True
                for s in seeds:
                    train_one(variant, s, proto, fold, cfg, sha, x, y, mask, out_dir)
                    n_runs += 1
    print(f'Done: {n_runs} fits in {time.time() - t_all:.1f}s', flush=True)


if __name__ == '__main__':
    main()
