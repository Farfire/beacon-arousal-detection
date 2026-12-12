"""Full-night sequence models (BiGRU, temporal CNN, 1D U-Net) for one protocol fold.

Usage: python fullnight_neural.py PROTOCOL FOLD GRID OUTDIR [NORM]
  PROTOCOL: v1 (configs/cv.json, loss on the exact 60,000 V1 fit seconds) or lono (configs/lono_v1.json, loss on every fit second)
  GRID: norm (4 normalizations x 3 models, fixed config) | arch (one normalization, context/imbalance/dropout grid) | smoke
Writes one .npz per run with calibration- and held-out-night probabilities at every checkpoint epoch,
and one .json with settings, losses, saturation diagnostics and runtime. No held-out label is read during training
or checkpoint diagnostics; held-out labels are only used later by fullnight_analyze.py for scoring.
"""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '2'
import sys, json, time, hashlib, platform, itertools
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import average_precision_score
from fullnight_common import neural_inputs, load_y, load_protocol, v1_fit_sample, NIGHTS, NORMS

torch.set_num_threads(2)
DEV = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() and os.environ.get('BEACON_CPU') != '1' else 'cpu')
CHECKPOINTS = tuple(int(e) for e in os.environ.get('BEACON_EPOCHS', '4,8,16,32').split(','))  # last = schedule length
SUFFIX = '' if CHECKPOINTS[-1] == 32 else f'_E{CHECKPOINTS[-1]}'
TOKENS_PER_BATCH = 16384


class LN(nn.Module):  # per-timestep LayerNorm over channels: independent of sequence length
    def __init__(self, c):
        super().__init__(); self.n = nn.LayerNorm(c)

    def forward(self, x):
        return self.n(x.transpose(1, 2)).transpose(1, 2)


class BiGRU(nn.Module):
    def __init__(self, cin, p, h=64):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(cin, h), nn.GELU(), nn.Dropout(p))
        self.gru = nn.GRU(h, h, num_layers=2, batch_first=True, bidirectional=True, dropout=p)
        self.out = nn.Sequential(nn.Dropout(p), nn.Linear(2 * h, 1))

    def forward(self, x):  # x (B,T,C)
        return self.out(self.gru(self.inp(x))[0]).squeeze(-1)


class Block(nn.Module):
    def __init__(self, c, d, p):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(c, c, 3, dilation=d, padding='same'), LN(c), nn.GELU(), nn.Dropout(p),
                               nn.Conv1d(c, c, 3, dilation=d, padding='same'), LN(c), nn.GELU(), nn.Dropout(p))

    def forward(self, x):
        return x + self.f(x)


class TCN(nn.Module):  # non-causal dilated residual CNN, receptive field ~ +-254 s
    def __init__(self, cin, p, w=64):
        super().__init__()
        self.inp = nn.Conv1d(cin, w, 1)
        self.blocks = nn.Sequential(*[Block(w, 2 ** i, p) for i in range(7)])
        self.out = nn.Conv1d(w, 1, 1)

    def forward(self, x):
        return self.out(self.blocks(self.inp(x.transpose(1, 2)))).squeeze(1)


def conv_block(a, b, p):
    return nn.Sequential(nn.Conv1d(a, b, 7, padding=3), LN(b), nn.GELU(), nn.Dropout(p), nn.Conv1d(b, b, 7, padding=3), LN(b), nn.GELU())


class UNet(nn.Module):  # 4 down-samplings (x16), skip connections
    def __init__(self, cin, p, ch=(32, 64, 128, 256)):
        super().__init__()
        self.enc = nn.ModuleList(); a = cin
        for c in ch:
            self.enc.append(conv_block(a, c, p)); a = c
        self.mid = conv_block(ch[-1], ch[-1], p)
        self.dec = nn.ModuleList([conv_block(2 * c, c2, p) for c, c2 in zip(ch[::-1], list(ch[::-1][1:]) + [ch[0]])])
        self.out = nn.Conv1d(ch[0], 1, 1)

    def forward(self, x):
        h = x.transpose(1, 2); skips = []
        for e in self.enc:
            h = e(h); skips.append(h); h = F.max_pool1d(h, 2)
        h = self.mid(h)
        for d, s in zip(self.dec, skips[::-1]):
            h = d(torch.cat([F.interpolate(h, scale_factor=2, mode='nearest'), s], 1))
        return self.out(h).squeeze(1)


MODELS = dict(gru=BiGRU, tcn=TCN, unet=UNet)
RUN_MODELS = os.environ.get('BEACON_MODELS', 'gru,tcn,unet').split(',')  # restrict a process to some models


@torch.no_grad()
def predict(model, x, L):
    """Overlapping windows of the training length L, stride L/2, keep the central L/2 of each window."""
    model.eval(); T = len(x); q, s = L // 4, L // 2
    n = int(np.ceil(T / s)); padded = np.concatenate([np.repeat(x[:1], q, 0), x, np.repeat(x[-1:], q + n * s - T + q, 0)])
    xt = torch.from_numpy(padded).to(DEV)
    wins = torch.stack([xt[i * s:i * s + L] for i in range(n)])
    out = torch.cat([model(wins[i:i + 64]) for i in range(0, n, 64)])[:, q:q + s].reshape(-1)[:T]
    return torch.sigmoid(out.float()).cpu().numpy()


def bce(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def short_event_loss_weights(target, multiplier):
    weights = np.ones(len(target), dtype=np.float32)
    edges = np.diff(np.pad(target, 1))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    for start, stop in zip(starts, stops):
        if stop - start <= 5:
            weights[start:stop] = multiplier
    return weights


def train_one(spec, x, y, mask, fold, out):
    torch.manual_seed(spec['seed']); rng = np.random.default_rng(spec['seed'])
    L, fit = spec['L'], fold['fit']
    model = MODELS[spec['model']](x[fit[0]].shape[1], spec['dropout']).to(DEV)
    ym = np.concatenate([y[r][mask[r]] for r in fit]); neg, pos = (ym == 0).sum(), (ym == 1).sum()
    pw = {'none': 1.0, 'sqrt': float(np.sqrt(neg / pos)), 'full': float(neg / pos)}[spec['pos_weight']]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=spec['weight_decay'])
    B = max(1, TOKENS_PER_BATCH // L); tokens = sum(len(y[r]) for r in fit)
    steps_per_epoch = max(1, tokens // (B * L)); total = steps_per_epoch * CHECKPOINTS[-1]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=total, pct_start=.1)
    gx = {r: torch.from_numpy(x[r]).to(DEV) for r in fit}
    short_weight = float(os.environ.get('BEACON_SHORT_WEIGHT', '1'))
    gy = {r: torch.from_numpy(y[r].astype(np.float32)).to(DEV) for r in fit}
    gm = {r: torch.from_numpy(mask[r].astype(np.float32) * short_event_loss_weights(y[r], short_weight)).to(DEV) for r in fit}
    lens = np.array([len(y[r]) for r in fit]); prob = lens / lens.sum()
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=DEV), reduction='none')
    log, preds, t0, step = [], {}, time.time(), 0
    for epoch in range(1, CHECKPOINTS[-1] + 1):
        model.train(); run = []
        for _ in range(steps_per_epoch):
            nights = rng.choice(len(fit), size=B, p=prob)
            starts = [rng.integers(0, lens[i] - L + 1) for i in nights]
            xb = torch.stack([gx[fit[i]][s:s + L] for i, s in zip(nights, starts)])
            yb = torch.stack([gy[fit[i]][s:s + L] for i, s in zip(nights, starts)])
            mb = torch.stack([gm[fit[i]][s:s + L] for i, s in zip(nights, starts)])
            loss = (lossf(model(xb), yb) * mb).sum() / mb.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); step += 1
            run.append(loss.item())
        if epoch in CHECKPOINTS:
            fitp = np.concatenate([predict(model, x[r], L)[mask[r]] for r in fit])
            calp = {r: predict(model, x[r], L) for r in fold['calibration']}
            cy = np.concatenate([y[r] for r in fold['calibration']]); cp = np.concatenate([calp[r] for r in fold['calibration']])
            for r in fold['validation']:
                preds[f'e{epoch}_{r}'] = predict(model, x[r], L)  # held-out labels are NOT read here
            for r, v in calp.items():
                preds[f'e{epoch}_{r}'] = v
            vp = np.concatenate([preds[f'e{epoch}_{r}'] for r in fold['validation']])
            log.append(dict(epoch=epoch, train_loss_weighted=float(np.mean(run)), fit_bce=bce(ym, fitp), cal_bce=bce(cy, cp),
                            cal_ap=float(average_precision_score(cy, cp)), fit_ap=float(average_precision_score(ym, fitp)),
                            sat_fit_gt99=float((fitp > .99).mean()), sat_fit_lt01=float((fitp < .01).mean()),
                            sat_cal_gt99=float((cp > .99).mean()), sat_cal_lt01=float((cp < .01).mean()),
                            sat_heldout_gt99=float((vp > .99).mean()), mean_prob_cal=float(cp.mean()), elapsed=round(time.time() - t0, 1)))
    np.savez_compressed(out / f"{spec['name']}.npz", **{k: v.astype(np.float32) for k, v in preds.items()})
    return dict(**spec, short_event_loss_weight=short_weight, pos_weight_value=pw, batch_size=B, steps_per_epoch=steps_per_epoch, total_steps=total,
                params=sum(p.numel() for p in model.parameters()), checkpoints=log, runtime_seconds=round(time.time() - t0, 1))


def grid(name, norm):
    if name.startswith('one:'):  # one:model,norm,L,pw,dropout,seed
        m, n, L, pw, d, sd = name[4:].split(',')  # sd may be a seed range like 2-4
        a, b = (sd.split('-') + [sd])[:2]
        return [dict(norm=n, model=m, L=int(L), pos_weight=pw, dropout=float(d), weight_decay=1e-2, seed=s) for s in range(int(a), int(b) + 1)]
    base = dict(L=1024, pos_weight='sqrt', dropout=.2, weight_decay=1e-2)
    if name == 'smoke':
        return [dict(base, norm='robust', model=m, seed=0) for m in MODELS]
    if name == 'norm':
        return [dict(base, norm=n, model=m, seed=s) for n in NORMS for m in RUN_MODELS for s in (0, 1)]
    if name == 'arch':
        return [dict(base, norm=norm, model=m, L=L, pos_weight=pw, dropout=d, seed=s)
                for m in RUN_MODELS for L in (256, 2048) for pw in ('none', 'sqrt') for d in (.1, .3) for s in (0, 1)]
    raise ValueError(name)


def main():
    proto, fold_id, gname, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    norm = sys.argv[5] if len(sys.argv) > 5 else 'robust'
    cfg, sha = load_protocol(proto); fold = cfg['folds'][fold_id]
    out = out / f'{proto}_fold{fold_id}'; out.mkdir(parents=True, exist_ok=True)
    y = {r: load_y(r) for r in NIGHTS}; lengths = {r: len(y[r]) for r in NIGHTS}
    mask = {r: np.ones(lengths[r], bool) for r in NIGHTS}
    if proto == 'v1':  # loss only on the exact V1 60,000 sampled fit seconds; inputs remain contiguous sequences
        idx = v1_fit_sample(fold, cfg['seed'] + fold['fold'], lengths); offs = np.cumsum([0] + [lengths[r] for r in fold['fit']])
        for i, r in enumerate(fold['fit']):
            mask[r] = np.zeros(lengths[r], bool); mask[r][idx[(idx >= offs[i]) & (idx < offs[i + 1])] - offs[i]] = True
    cache = {}
    for spec in grid(gname, norm):
        spec['name'] = '{model}_{norm}_L{L}_pw{pos_weight}_d{dropout}'.format(**spec) + SUFFIX + '_s{seed}'.format(**spec)
        spec['seed'] = 1000 * (cfg['seed'] + fold['fold']) + spec['seed']
        if (out / f"{spec['name']}.json").exists():
            continue
        if spec['norm'] not in cache:
            cache[spec['norm']] = neural_inputs(spec['norm'], fold['fit'])
        res = train_one(spec, cache[spec['norm']], y, mask, fold, out)
        res.update(protocol=proto, protocol_sha256=sha, fold=fold, loss_mask='V1 60,000 sampled fit seconds' if proto == 'v1' else 'all fit seconds',
                   optimizer='AdamW lr 1e-3 OneCycle (10% warm-up), grad-clip 1.0', tokens_per_batch=TOKENS_PER_BATCH,
                   inference='overlapping windows of length L, stride L/2, central half kept; edge-replicated padding',
                   versions=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                                 cuda=torch.version.cuda, device=torch.cuda.get_device_name() if DEV == 'cuda' else DEV + ' ' + platform.machine()),
                   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        (out / f"{spec['name']}.json").write_text(json.dumps(res, indent=1))
        print(spec['name'], res['runtime_seconds'], res['checkpoints'][-1]['cal_ap'], flush=True)


if __name__ == '__main__':
    main()
