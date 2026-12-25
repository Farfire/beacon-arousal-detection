"""Approach 41 trainer. Usage: doctors_train.py DATA_DIR OUT_DIR [--models a,b] [--protocols v1,lono,cv10] [--seeds 0-4] [--smoke]

DATA_DIR holds enriched_v1_{r}.npy, target_{r}.npy (nights 0-9 only) and sub4_{r}.npy.
Candidate C training recipe throughout; saves epoch-32 probabilities for calibration, validation and unlabelled test nights.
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
DEV = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
ROOT = Path(__file__).resolve().parents[1]
NIGHTS, TEST = range(10), range(10, 15)
EPOCHS, TOKENS = 32, 16384


def rankgauss(x):
    r = x.argsort(0, kind='stable').argsort(0, kind='stable')
    return ndtri((r + .5) / len(x))


def contrast(m, w):
    """Causal: value minus the mean of the previous w seconds."""
    c = np.cumsum(np.concatenate([np.zeros((1, m.shape[1])), np.repeat(m[:1], w, 0), m]), 0)
    return m - (c[w:-1] - c[:-w - 1]) / w


def inputs(x, windows):
    m = x[:, :120].astype(np.float64)
    return np.column_stack([rankgauss(np.concatenate([m] + [contrast(m, w) for w in windows], 1)), x[:, 120:]]).astype(np.float32)


class LN(nn.Module):
    def __init__(self, c):
        super().__init__(); self.n = nn.LayerNorm(c)

    def forward(self, x):
        return self.n(x.transpose(1, 2)).transpose(1, 2)


class Block(nn.Module):
    def __init__(self, c, d, p):
        super().__init__()
        self.f = nn.Sequential(*[m for _ in range(2) for m in (nn.Conv1d(c, c, 3, dilation=d, padding='same'), LN(c), nn.GELU(), nn.Dropout(p))])

    def forward(self, x):
        return x + self.f(x)


class TCN(nn.Module):
    def __init__(self, cin, p, w=64):
        super().__init__()
        self.inp = nn.Conv1d(cin, w, 1)
        self.blocks = nn.Sequential(*[Block(w, 2 ** i, p) for i in range(7)])
        self.out = nn.Conv1d(w, 1, 1)

    def forward(self, x):
        return self.out(self.blocks(self.inp(x.transpose(1, 2)))).squeeze(1)


class BiGRU(nn.Module):
    def __init__(self, cin, p, h=64):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(cin, h), nn.GELU(), nn.Dropout(p))
        self.rnn = nn.GRU(h, h, 2, batch_first=True, bidirectional=True, dropout=p)
        self.out = nn.Sequential(nn.Dropout(p), nn.Linear(2 * h, 1))

    def forward(self, x):
        return self.out(self.rnn(self.inp(x))[0]).squeeze(-1)


def conv_block(a, b, p):
    return nn.Sequential(nn.Conv1d(a, b, 7, padding=3), LN(b), nn.GELU(), nn.Dropout(p), nn.Conv1d(b, b, 7, padding=3), LN(b), nn.GELU())


class UNet(nn.Module):
    def __init__(self, cin, p, ch=(32, 64, 128, 256), bottleneck=0):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv1d(cin, bottleneck, 1), LN(bottleneck), nn.GELU(), nn.Dropout(p)) if bottleneck else nn.Identity()
        self.enc = nn.ModuleList(); a = bottleneck or cin
        for c in ch:
            self.enc.append(conv_block(a, c, p)); a = c
        self.mid = conv_block(ch[-1], ch[-1], p)
        self.dec = nn.ModuleList([conv_block(2 * c, d, p) for c, d in zip(ch[::-1], list(ch[::-1][1:]) + [ch[0]])])
        self.out = nn.Conv1d(ch[0], 1, 1)

    def forward(self, x):
        h, skips = self.proj(x.transpose(1, 2)), []
        for e in self.enc:
            h = e(h); skips.append(h); h = F.max_pool1d(h, 2)
        h = self.mid(h)
        for d, s in zip(self.dec, skips[::-1]):
            h = d(torch.cat([F.interpolate(h, scale_factor=2, mode='nearest'), s], 1))
        return self.out(h).squeeze(1)


def rotary(q):
    n, d = q.shape[-2], q.shape[-1] // 2
    a = torch.arange(n, device=q.device)[:, None] * 10000 ** (-torch.arange(d, device=q.device) / d)
    x, y = q[..., :d], q[..., d:]
    return torch.cat([x * a.cos() - y * a.sin(), x * a.sin() + y * a.cos()], -1)


class ConformerBlock(nn.Module):
    def __init__(self, w, p, heads=4, k=15):
        super().__init__()
        ff = lambda: nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 2 * w), nn.GELU(), nn.Dropout(p), nn.Linear(2 * w, w), nn.Dropout(p))
        self.f1, self.f2, self.h = ff(), ff(), heads
        self.na, self.qkv, self.o = nn.LayerNorm(w), nn.Linear(w, 3 * w), nn.Linear(w, w)
        self.nc, self.p1 = nn.LayerNorm(w), nn.Linear(w, 2 * w)
        self.dw, self.nd, self.p2 = nn.Conv1d(w, w, k, padding=k // 2, groups=w), nn.LayerNorm(w), nn.Linear(w, w)
        self.drop, self.end = nn.Dropout(p), nn.LayerNorm(w)

    def forward(self, x):
        x = x + .5 * self.f1(x)
        b, t, w = x.shape
        q, k, v = self.qkv(self.na(x)).view(b, t, 3, self.h, w // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(rotary(q), rotary(k), v)
        x = x + self.drop(self.o(a.transpose(1, 2).reshape(b, t, w)))
        c = self.dw(F.glu(self.p1(self.nc(x)), -1).transpose(1, 2)).transpose(1, 2)
        x = x + self.drop(self.p2(F.silu(self.nd(c))))
        return self.end(x + .5 * self.f2(x))


class Conformer(nn.Module):
    def __init__(self, cin, p, w=96, n=4):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(cin, w), nn.LayerNorm(w), nn.Dropout(p))
        self.blocks = nn.Sequential(*[ConformerBlock(w, p) for _ in range(n)])
        self.out = nn.Linear(w, 1)

    def forward(self, x):
        return self.out(self.blocks(self.inp(x))).squeeze(-1)


class Sub4(nn.Module):
    """4 Hz front end: input is B x L x (4*192 int8-scaled + 6 stage); strided to 1 Hz, then a 1 Hz sequence head."""
    def __init__(self, head, p, w=64):
        super().__init__()
        self.inp = nn.Sequential(nn.Conv1d(192, w, 1), LN(w), nn.GELU(), nn.Dropout(p))
        self.local = nn.Sequential(*[Block(w, d, p) for d in (1, 2, 4)])
        self.down = nn.Conv1d(w, w, 4, stride=4)
        self.head = head(w + 6, p)

    def forward(self, x):
        b, t, _ = x.shape
        h = self.down(self.local(self.inp(x[..., :768].reshape(b, 4 * t, 192).transpose(1, 2)))).transpose(1, 2)
        return self.head(torch.cat([h, x[..., 768:]], -1))


class Raw(nn.Module):
    """100 Hz waveform front end (B x L x (1300 samples + 6 stage)): 100 -> 20 -> 4 -> 1 Hz, then a 1 Hz sequence head."""
    def __init__(self, head, p, w=64):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(13, w, 25, stride=5, padding=10), LN(w), nn.GELU(), Block(w, 1, p), Block(w, 2, p),
                                 nn.Conv1d(w, w, 5, stride=5), LN(w), nn.GELU(), Block(w, 1, p), Block(w, 2, p), nn.Conv1d(w, w, 4, stride=4))
        self.head = head(w + 6, p)

    def forward(self, x):
        b, t, _ = x.shape
        h = self.net(x[..., :1300].reshape(b, 100 * t, 13).transpose(1, 2)).transpose(1, 2)
        return self.head(torch.cat([h, x[..., 1300:]], -1))


class Fuse(nn.Module):
    """4 Hz front end plus the 246 onset-contrast columns at 1 Hz (B x L x (768 + 246)). aug: drop whole channels during training."""
    def __init__(self, head, p, aug=0., w=64):
        super().__init__()
        self.four = Sub4(lambda c, q: nn.Identity(), p, w)
        self.one = nn.Sequential(nn.Linear(246, w), nn.LayerNorm(w), nn.GELU(), nn.Dropout(p))
        self.head, self.aug = head(2 * w + 6, p), aug

    def forward(self, x):
        if self.training and self.aug:  # zero = the median of a rank-Gauss column; same channels at both resolutions
            k = (torch.rand(len(x), 1, 12, device=x.device) >= self.aug).float()
            a = k[..., None].expand(-1, 4, -1, 16).reshape(len(x), 1, 768)
            x = x * torch.cat([a, chan_mask(k[:, 0]).unsqueeze(1), torch.ones(len(x), 1, 6, device=x.device)], -1)
        return self.head(torch.cat([self.four(torch.cat([x[..., :768], x[..., -6:]], -1)), self.one(x[..., 768:])], -1))


CHAN_OF_COL = torch.arange(12).repeat_interleave(10).repeat(2)  # 10 measurements per channel, then their contrasts


class ChannelDrop(nn.Module):
    """Hide whole channels (set to the rank-Gauss median, 0) for a training window; kind is 'o15' or 'sub4'."""
    def __init__(self, net, kind, p):
        super().__init__(); self.net, self.kind, self.p = net, kind, p

    def forward(self, x):
        if self.training:
            k = (torch.rand(len(x), 12, device=x.device) >= self.p).float()
            m = chan_mask(k) if self.kind == 'o15' else k[:, None, :, None].expand(-1, 4, -1, 16).reshape(len(x), 768)
            x = x * torch.cat([m, torch.ones(len(x), 6, device=x.device)], 1)[:, None]
        return self.net(x)


def chan_mask(k):
    """B x 12 channel mask -> B x 240 mask for the enriched_onset15 columns (see CHAN_OF_COL)."""
    return k[:, CHAN_OF_COL.to(k.device)]


# name: (input, L, builder)
MODELS = {
    'gru_o15': ('o15', 256, lambda: BiGRU(246, .1)),
    'unet_o15bn': ('o15', 2048, lambda: UNet(246, .3, bottleneck=64)),
    'conformer_o15': ('o15', 256, lambda: Conformer(246, .2)),
    'sub4_tcn': ('sub4', 256, lambda: Sub4(TCN, .2)),
    'sub4_gru': ('sub4', 256, lambda: Sub4(BiGRU, .2)),
    # Existing members, only retrained under CV10 (their V1/LONO banks are archived).
    'tcn_o15': ('o15', 256, lambda: TCN(246, .1)),
    'tcn_o5_15': ('o5_15', 256, lambda: TCN(366, .1)),
    'gru_c': ('base', 256, lambda: BiGRU(126, .1)),
    'unet_c': ('base', 2048, lambda: UNet(126, .1)),
    # Approach 42
    'raw_tcn': ('raw', 256, lambda: Raw(TCN, .2)),
    'fuse4_tcn': ('fuse', 256, lambda: Fuse(TCN, .2)),
    'fuse4_gru': ('fuse', 256, lambda: Fuse(BiGRU, .2)),
    'fuse4_tcn_aug': ('fuse', 256, lambda: Fuse(TCN, .2, aug=.15)),
    # Approach 43
    'tcn_o15_aug': ('o15', 256, lambda: ChannelDrop(TCN(246, .1), 'o15', .15)),
    'sub4_tcn_aug': ('sub4', 256, lambda: ChannelDrop(Sub4(TCN, .2), 'sub4', .15)),
    'fuse4_tcn_aug30': ('fuse', 256, lambda: Fuse(TCN, .2, aug=.30)),
    'fuse4_gru_aug': ('fuse', 256, lambda: Fuse(BiGRU, .2, aug=.15)),
}
NEW = list(MODELS)[:5]


def to_float(x):
    if x.dtype == torch.int8:  # sub4: rank-Gauss columns stored x32, stage one-hots stored as 0/1
        x = x.float(); x = torch.cat([x[..., :768] / 32, x[..., 768:]], -1)
    elif x.dtype == torch.int16:  # raw: everything stored x1000
        x = x.float() / 1000
    return x.float()


@torch.no_grad()
def predict(model, x, L):
    model.eval(); T, q, s = len(x), L // 4, L // 2
    n = -(-T // s)
    pad = torch.cat([x[:1].expand(q, -1), x, x[-1:].expand(n * s - T + 2 * q, -1)])
    w = [torch.stack([pad[i * s:i * s + L] for i in range(j, min(j + 64, n))]) for j in range(0, n, 64)]
    return torch.sigmoid(torch.cat([model(to_float(b)) for b in w])[:, q:q + s].reshape(-1)[:T].float()).cpu().numpy()


def train(name, seed_idx, proto, cfg, fold, X, y, mask, path):
    kind, L, build = MODELS[name]
    seed = 1000 * (cfg['seed'] + fold['fold']) + seed_idx
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    fit, t0 = fold['fit'], time.time()
    model = build().to(DEV)
    ym = np.concatenate([y[r][mask[r]] for r in fit]); pw = float(np.sqrt((ym == 0).sum() / (ym == 1).sum()))
    lens = np.array([len(y[r]) for r in fit]); offs = np.cumsum(np.r_[0, lens[:-1]])
    x = torch.cat([X[r] for r in fit])
    yy = torch.from_numpy(np.concatenate([y[r] for r in fit]).astype(np.float32)).to(DEV)
    mm = torch.from_numpy(np.concatenate([mask[r] for r in fit]).astype(np.float32)).to(DEV)
    B = TOKENS // L; steps = int(lens.sum()) // (B * L); span = torch.arange(L, device=DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps * EPOCHS, pct_start=.1)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=DEV), reduction='none')
    model.train()
    for _ in range(steps * EPOCHS):
        nn_ = rng.choice(len(fit), size=B, p=lens / lens.sum())
        st = offs[nn_] + rng.integers(0, lens[nn_] - L + 1)
        i = torch.from_numpy(st).to(DEV)[:, None] + span
        loss = (lossf(model(to_float(x[i])), yy[i]) * mm[i]).sum() / mm[i].sum().clamp(min=1)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); sched.step()
    out = {str(r): predict(model, X[r], L) for r in [*fold['calibration'], *fold['validation'], *TEST] if r in X}
    assert all(np.isfinite(v).all() for v in out.values())
    ev = fold['calibration'] or fold['validation']
    meta = dict(model=name, input=kind, L=L, seed=seed, seed_idx=seed_idx, protocol=proto, fold=fold, pos_weight=pw, batch=B, epochs=EPOCHS,
                steps=steps * EPOCHS, params=sum(p.numel() for p in model.parameters()), last_loss=float(loss.item()),
                # Labelled "cal" only when the fold has calibration nights; CV10 reports its held-out night.
                ap_on='calibration' if fold['calibration'] else 'validation',
                ap=float(average_precision_score(np.concatenate([y[r] for r in ev]), np.concatenate([out[str(r)] for r in ev]))),
                runtime_seconds=round(time.time() - t0, 1), torch=torch.__version__, numpy=np.__version__, python=platform.python_version(),
                device=torch.cuda.get_device_name() if DEV == 'cuda' else DEV, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    np.savez(path.with_suffix('.npz'), **out)
    path.write_text(json.dumps(meta))
    print(proto, fold['fold'], name, seed_idx, meta['runtime_seconds'], 's', meta['ap_on'], 'AP', round(meta['ap'], 4), flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument('data', type=Path); a.add_argument('out', type=Path)
    a.add_argument('--models', default=''); a.add_argument('--protocols', default='v1,lono,cv10')
    a.add_argument('--seeds', default='0-4'); a.add_argument('--smoke', action='store_true')
    a = a.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    lo, hi = (a.seeds.split('-') * 2)[:2]
    want = a.models.split(',') if a.models else list(MODELS)
    todo = []
    for s in range(int(lo), int(hi) + 1):  # seed-major, so partial results stay balanced across folds
        for proto in a.protocols.split(','):
            cfg = json.loads((ROOT / 'configs' / {'v1': 'cv.json', 'lono': 'lono_v1.json', 'cv10': 'cv10_v1.json'}[proto]).read_text())
            for fold in cfg['folds']:
                todo += [(m, s, proto, cfg, fold) for m in want if a.models or proto == 'cv10' or m in NEW]
    if a.smoke:
        global EPOCHS
        EPOCHS = 1
        todo = [(m, 0, 'v1', json.loads((ROOT / 'configs/cv.json').read_text()), json.loads((ROOT / 'configs/cv.json').read_text())['folds'][0]) for m in want]
    kinds = {MODELS[t[0]][0] for t in todo}
    y = {r: np.load(a.data / f'target_{r}.npy').astype(np.int8) for r in NIGHTS}
    X = {q: {} for q in kinds}
    for r in [*NIGHTS, *TEST]:
        p = a.data / f'enriched_v1_{r}.npy'
        if not p.exists():
            assert r in TEST; print('no test night', r); continue
        e = np.load(p); assert e.shape[1] == 126
        for q in kinds:
            if q == 'raw':
                v = np.load(a.data / f'raw100_{r}.npy'); assert v.shape == (100 * len(e), 13)
                v = np.concatenate([v.reshape(len(e), 1300), (e[:, 120:] * 1000).astype(np.int16)], 1)
            elif q in ('sub4', 'fuse'):
                v = np.load(a.data / f'sub4_{r}.npy'); assert v.shape == (4 * len(e), 192)
                v = v.reshape(len(e), 768)
                v = (np.concatenate([v, e[:, 120:].astype(np.int8)], 1) if q == 'sub4'
                     else np.concatenate([v / 32, inputs(e, (15,))], 1).astype(np.float16))
            else:
                v = inputs(e, {'base': (), 'o15': (15,), 'o5_15': (5, 15)}[q])
            X[q][r] = torch.from_numpy(v).to(DEV)
    print(DEV, len(todo), 'fits', flush=True)
    for m, s, proto, cfg, fold in todo:
        d = a.out / f"{proto}_fold{fold['fold']}"; d.mkdir(parents=True, exist_ok=True)
        path = d / f'{m}_s{s}.json'
        try:  # several workers share OUT_DIR; delete stale .claim files (no matching .json) before a restart
            path.with_suffix('.claim').touch(exist_ok=False)
        except FileExistsError:
            continue
        mask = {r: np.ones(len(y[r]), bool) for r in fold['fit']}
        if proto == 'v1':  # loss only on the shared 60,000 V1 fit seconds
            idx = np.random.default_rng(cfg['seed'] + fold['fold']).choice(sum(len(y[r]) for r in fold['fit']), 60000, replace=False)
            full = np.zeros(sum(len(y[r]) for r in fold['fit']), bool); full[idx] = True
            mask = dict(zip(fold['fit'], np.split(full, np.cumsum([len(y[r]) for r in fold['fit']])[:-1])))
        train(m, s, proto, cfg, fold, X[MODELS[m][0]], y, mask, path)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
