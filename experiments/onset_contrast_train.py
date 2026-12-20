"""Explicit 15-second onset-contrast full-night neural training (Approach 38).

Trains TCN (L=256, d=0.1) and 1D U-Net (L=2048, d=0.1) with exact Candidate C
masked BCEWithLogitsLoss(pos_weight=sqrt(neg/pos)) on 246-channel inputs:
  [rankgauss(M_t), rankgauss(M_t - mean(M_{t-15..t-1})), stage_onehot_6]
across V1 (configs/cv.json, 60k sampled fit seconds) and LONO
(configs/lono_v1.json, all fit seconds) for matched seeds s0 and s1.

Usage:
  .venv/bin/python experiments/onset_contrast_train.py [--smoke] [--protocols v1,lono] [--models tcn,unet] [--seeds 0,1]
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
import torch.nn.functional as F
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
OUT_MODELS = ROOT / 'artifacts/onset_contrast_neural/models'

NIGHTS = tuple(range(10))
CHECKPOINTS = (4, 8, 16, 32)
TOKENS_PER_BATCH = 16384
ONSET_WIN = 15
CIN = 246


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


def compute_onset_contrast(m: np.ndarray, win: int = ONSET_WIN) -> np.ndarray:
    """Strictly causal exclusive past-`win` second onset contrast: M[t] - mean(M[max(0, t-win)..max(0, t-1)])."""
    m64 = m.astype(np.float64)
    padded = np.concatenate([np.repeat(m64[:1], win, axis=0), m64], axis=0)
    csum = np.concatenate([np.zeros((1, m64.shape[1]), dtype=np.float64), np.cumsum(padded, axis=0)], axis=0)
    past_mean = (csum[win:-1] - csum[:-win - 1]) / float(win)
    assert past_mean.shape == m64.shape
    return (m64 - past_mean).astype(np.float64)


def normalize_onset15_rankgauss(x: np.ndarray) -> np.ndarray:
    """Label-free per-night rank-Gauss of [120 raw measurements, 120 causal past-15s onset deltas] + 6 stage one-hots."""
    m = x[:, :120].astype(np.float64)
    s = x[:, 120:]
    delta = compute_onset_contrast(m, ONSET_WIN)
    cont = np.concatenate([m, delta], axis=1)
    ranks = cont.argsort(0, kind='stable').argsort(0, kind='stable')
    out = ndtri((ranks + 0.5) / len(cont))
    res = np.column_stack([out, s]).astype(np.float32)
    assert res.shape == (len(x), CIN) and np.isfinite(res).all()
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
    """Candidate C dilated residual TCN with cin=246 (receptive field ~ +-254 s, 190,593 params)."""
    def __init__(self, cin: int, p: float, w: int = 64):
        super().__init__()
        self.inp = nn.Conv1d(cin, w, 1)
        self.blocks = nn.Sequential(*[Block(w, 2 ** i, p) for i in range(7)])
        self.out = nn.Conv1d(w, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.blocks(self.inp(x.transpose(1, 2)))).squeeze(1)


def conv_block(a: int, b: int, p: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(a, b, 7, padding=3), LN(b), nn.GELU(), nn.Dropout(p),
        nn.Conv1d(b, b, 7, padding=3), LN(b), nn.GELU(),
    )


class UNet(nn.Module):
    """Candidate C 1D U-Net with cin=246 (4 downsamplings x16, 2,663,073 params)."""
    def __init__(self, cin: int, p: float, ch=(32, 64, 128, 256)):
        super().__init__()
        self.enc = nn.ModuleList()
        a = cin
        for c in ch:
            self.enc.append(conv_block(a, c, p))
            a = c
        self.mid = conv_block(ch[-1], ch[-1], p)
        self.dec = nn.ModuleList([
            conv_block(2 * c, c2, p)
            for c, c2 in zip(ch[::-1], list(ch[::-1][1:]) + [ch[0]])
        ])
        self.out = nn.Conv1d(ch[0], 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.transpose(1, 2)
        skips = []
        for e in self.enc:
            h = e(h)
            skips.append(h)
            h = F.max_pool1d(h, 2)
        h = self.mid(h)
        for d, s in zip(self.dec, skips[::-1]):
            h = d(torch.cat([F.interpolate(h, scale_factor=2, mode='nearest'), s], 1))
        return self.out(h).squeeze(1)


ARCH_SPECS = {
    'tcn': dict(cls=TCN, L=256, dropout=0.1, weight_decay=1e-2),
    'unet': dict(cls=UNet, L=2048, dropout=0.1, weight_decay=1e-2),
}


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


def train_one(model_name: str, seed_idx: int, proto: str, fold: dict, cfg: dict, proto_sha: str,
              x: dict, y: dict, mask: dict, out_dir: Path) -> dict:
    arch = ARCH_SPECS[model_name]
    L = arch['L']
    dropout = arch['dropout']
    wd = arch['weight_decay']
    seed = 1000 * (cfg['seed'] + fold['fold']) + seed_idx
    run_name = f'{model_name}_onset15_rankgauss_L{L}_bcepwsqrt_d{dropout}_s{seed_idx}'
    json_path = out_dir / f'{run_name}.json'
    npz_path = out_dir / f'{run_name}.npz'
    if json_path.exists() and npz_path.exists():
        return json.loads(json_path.read_text())

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    fit = fold['fit']
    model = arch['cls'](CIN, dropout).to(DEV)
    ym = np.concatenate([y[r][mask[r]] for r in fit])
    pos = float(ym.sum())
    neg = float(len(ym) - pos)
    pw = float(np.sqrt(neg / pos))

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=wd)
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
                preds[f'e{epoch}_{r}'] = predict(model, x[r], L)  # held-out labels NOT read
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
        model=model_name,
        features='enriched_v1(120) + causal_past15s_onset_contrast(120) [rankgauss per night] + stage_onehot(6)',
        cin=CIN,
        onset_window_seconds=ONSET_WIN,
        norm='rankgauss',
        L=L,
        loss='BCEWithLogitsLoss(pos_weight=sqrt(neg/pos))',
        pos_weight_value=pw,
        dropout=dropout,
        weight_decay=wd,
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
    print(f"[{proto} f{fold['fold']}] {run_name}: {meta['runtime_seconds']}s | cal_ap={log[-1]['cal_ap']:.5f} | mean_p={log[-1]['mean_prob_cal']:.4f}", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true', help='Run only v1 fold 0 tcn s0')
    ap.add_argument('--protocols', default='v1,lono')
    ap.add_argument('--models', default='tcn,unet')
    ap.add_argument('--seeds', default='0,1')
    args = ap.parse_args()

    print(f'Device: {DEV} | torch {torch.__version__} | threads={torch.get_num_threads()} | cin={CIN}', flush=True)
    x = {r: normalize_onset15_rankgauss(load_enriched(r)) for r in NIGHTS}
    y = {r: load_y(r) for r in NIGHTS}
    lengths = {r: len(y[r]) for r in NIGHTS}

    protocols = ['v1'] if args.smoke else args.protocols.split(',')
    models = ['tcn'] if args.smoke else args.models.split(',')
    seeds = [0] if args.smoke else [int(s) for s in args.seeds.split(',')]

    t_all = time.time()
    n_runs = 0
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
            for m in models:
                for s in seeds:
                    train_one(m, s, proto, fold, cfg, sha, x, y, mask, out_dir)
                    n_runs += 1
    print(f'Done: {n_runs} fits in {time.time() - t_all:.1f}s', flush=True)


if __name__ == '__main__':
    main()
