"""Approach 45 trainer: OSF-Base (pretrained sleep transformer) with per-second heads.
Usage: osf_train.py DATA_DIR WEIGHTS OUT_DIR [--models a,b] [--protocols v1,lono,cv10] [--seeds 0-4] [--lr 5e-5] [--epochs 10] [--folds 0,1] [--tag x]
DATA_DIR holds enriched_v1_{r}.npy, raw100_{r}.npy and target_{r}.npy (nights 0-9 only). Same folds, seeds, loss and output files as doctors_train.py."""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import doctors_train as T  # sets the 2-thread limit
import argparse
import hashlib
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import resample_poly
from sklearn.metrics import average_precision_score
from torch.utils.checkpoint import checkpoint
from vit1d_cls import Attention, vit_base

DEV, HZ, WIN = T.DEV, 64, 30
# raw100 columns: ECG, EMG, EOG1, EOG2, C3-M2, C4-M1, then substitutes F3-M2, O1-M2, O2-M1
COLS = [11, 10, 8, 9, 0, 1, 3, 6, 7]
SLOT = [0, 1, 8, 9, 10, 11]  # OSF channel order: ECG chin legs(2) | ABD THX NP SN | EOG1 EOG2 C3 C4
MODELS = {'osf_frozen_tcn': (True, False, True), 'osf_frozen_fuse': (True, True, True), 'osf_ft_tcn': (False, False, True),
          'osf_ft_fuse': (False, True, True), 'osf_scratch_tcn': (False, False, False),
          'hyp_frozen_tcn': (True, False, True), 'hyp_frozen_fuse': (True, True, True),
          'osf4_frozen_fuse': (True, True, True), 'osf4_ft_fuse': (False, True, True)}  # frozen, use o15, pretrained
views = lambda name: (0, 1) if name.startswith('osf4') else (0,)  # Approach 48: a second pass reads F3 and O1/O2


def sdpa(self, x):
    q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in self.to_qkv(x).chunk(3, -1))
    return self.to_out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))


ORIGINAL = Attention.forward
Attention.forward = sdpa


def waves(raw, sec):
    """100 Hz int16 night -> sec x 64 x 9, z-scored per night and clipped at 6 (OSF preprocessing)."""
    v = resample_poly(raw[:, COLS].astype(np.float32), 16, 25, axis=0)[:sec * HZ]
    v = np.clip((v - v.mean(0)) / v.std(0), -6, 6)
    return torch.from_numpy(v.reshape(sec, HZ, 9).astype(np.float16)).to(DEV)


def layout(w, train, view=0):
    """B x S x 64 x 9 -> B x 12 x (64 S), with montage swaps, gain jitter and channel dropout during training."""
    b, s = w.shape[:2]
    w = w.float().permute(0, 3, 1, 2).reshape(b, 9, s * HZ)
    use = torch.arange(6, device=w.device).repeat(b, 1)
    if view:
        use[:, 4] = 6; use[:, 5] = 8
        if train:
            use[:, 5] = torch.randint(7, 9, (b,), device=w.device)
    elif train:
        left = torch.tensor([4, 4, 4, 6, 7], device=w.device); right = torch.tensor([5, 5, 5, 5, 8], device=w.device)
        use[:, 4] = left[torch.randint(5, (b,), device=w.device)]; use[:, 5] = right[torch.randint(5, (b,), device=w.device)]
    x = w.gather(1, use[..., None].expand(-1, -1, s * HZ))
    if train:
        keep = torch.rand(b, 6, 1, device=w.device) >= .15
        keep[:, 4] |= ~keep[:, 5]  # always one EEG channel
        x = x * keep * torch.empty(b, 6, 1, device=w.device).uniform_(.8, 1.25)
    out = x.new_zeros(b, 12, s * HZ); out[:, SLOT] = x
    return out


class Net(nn.Module):
    def __init__(self, frozen, o15, vit=None, dim=3072, w=64, p=.2, vs=(0,)):
        super().__init__()
        self.vit, self.frozen, self.o15 = None if frozen else vit, frozen, o15
        self.inp = nn.Sequential(nn.Linear(dim if frozen else 1536 * len(vs), w), nn.LayerNorm(w), nn.GELU(), nn.Dropout(p))
        if o15:
            self.one = nn.Sequential(nn.Linear(246, w), nn.LayerNorm(w), nn.GELU(), nn.Dropout(p))
        self.head = T.TCN(w * (1 + o15) + 6, p)

    def forward(self, tok, e):
        """tok: B x L x D tokens, e: B x L x 246 onset-contrast columns whose last 6 are the stages."""
        h = [self.inp(tok)]
        if self.o15:
            if self.training:  # hide whole channels in our own measurements too
                k = (torch.rand(len(e), 12, device=e.device) >= .15).float()
                e = e * torch.cat([T.chan_mask(k), torch.ones(len(e), 6, device=e.device)], 1)[:, None]
            h.append(self.one(e))
        return self.head(torch.cat(h + [e[..., -6:]], -1))


def encode(vit, x, layers=()):
    """B x 12 x 1920 -> B x 30 x D. Tokens of the ECG/EMG and EOG/EEG groups; the respiratory group is empty here."""
    t, _ = vit.to_tokens_2d(x)
    h = torch.cat([vit.cls_token.expand(len(x), -1, -1), t], 1) + vit.pos_embedding
    out = []
    for i in range(vit.depth):
        h = getattr(vit, f'block{i}')(h)
        if i + 1 in layers:
            out.append(h)
    out = out or [vit.norm(h)]
    return torch.cat([o[:, a:a + WIN] for o in out for a in (1, 1 + 2 * WIN)], -1)


def encode_views(vit, w, train, layers=(), vs=(0,)):
    if train and len(vs) > 1:  # two passes do not fit in 9.5 GB: recompute each one in the backward pass (same gradients, slower)
        return torch.cat([checkpoint(encode, vit, layout(w, train, v), layers, use_reentrant=False) for v in vs], -1)
    return torch.cat([encode(vit, layout(w, train, v), layers) for v in vs], -1)


def amp():
    return torch.autocast('cuda', torch.bfloat16, enabled=DEV == 'cuda')


@torch.no_grad()
def night_tokens(vit, w, layers=(), vs=(0,), dev=None):
    """Whole-night tokens: 30 s windows every 10 s, middle 10 s kept."""
    vit.eval(); n = len(w); m = -(-n // 10)
    pad = torch.cat([w[:1].expand(10, -1, -1), w, w[-1:].expand(m * 10 - n + 10, -1, -1)])
    out = []
    for j in range(0, m, 64):
        b = torch.stack([pad[i * 10:i * 10 + WIN] for i in range(j, min(j + 64, m))])
        with amp():
            out.append(encode_views(vit, b, False, layers, vs)[:, 10:20].float().to(dev or DEV))
    return torch.cat(out).flatten(0, 1)[:n]


def load_vit(weights, pretrained=True, seed=0):
    torch.manual_seed(seed)
    vit = vit_base(num_leads=12, seq_len=1920, patch_size=64, lead_wise=1, patch_size_ch=4, drop_path_rate=.1)
    if pretrained:
        vit.load_state_dict(torch.load(weights, map_location='cpu', weights_only=False)['state_dict'], strict=True)
    return vit.to(DEV)


@torch.no_grad()
def predict(net, tok, e, L=256):
    net.eval(); n, q, s = len(tok), L // 4, L // 2; m = -(-n // s)
    pad = lambda x: torch.cat([x[:1].expand(q, -1), x, x[-1:].expand(m * s - n + 2 * q, -1)])
    a, b = pad(tok), pad(e)
    f = lambda v, j: torch.stack([v[i * s:i * s + L] for i in range(j, min(j + 64, m))]).float()
    return torch.sigmoid(torch.cat([net(f(a, j), f(b, j)) for j in range(0, m, 64)])[:, q:q + s].reshape(-1)[:n]).cpu().numpy()


def groups(net, lr, decay=.75):
    """Head at 1e-3; transformer with layer-wise decay so early layers barely move."""
    g = [dict(params=[p for k, p in net.named_parameters() if not k.startswith('vit.')], lr=1e-3)]
    if net.vit is not None:
        by = {}
        for k, p in net.vit.named_parameters():
            if k == 'lead_emb.weight':
                continue
            d = int(k.split('.')[0][5:]) + 1 if k.startswith('block') else 13 if k.startswith('norm') else 0
            by.setdefault(d, []).append(p)
        g += [dict(params=v, lr=lr * decay ** (13 - d)) for d, v in by.items()]
    return g


def train(name, s_idx, proto, cfg, fold, W, E, FEAT, y, mask, path, a):
    frozen, o15, pre = MODELS[name]; seed = 1000 * (cfg['seed'] + fold['fold']) + s_idx
    vit = None if frozen else load_vit(a.weights, pre, seed)
    truth = y
    torch.manual_seed(seed); rng = np.random.default_rng(seed); t0 = time.time()
    net = Net(frozen, o15, vit, FEAT[0].shape[1] if frozen else 0, vs=views(name)).to(DEV); fit = fold['fit']
    ym = np.concatenate([y[r][mask[r]] for r in fit]); pw = float(np.sqrt((ym == 0).sum() / (ym == 1).sum()))
    if a.pseudo:  # Approach 46: every unlabelled night of this fold, with teacher probabilities as soft targets at half weight
        t = np.load(a.pseudo / f"{proto}_fold{fold['fold']}.npz"); extra = [*fold['calibration'], *fold['validation'], *T.TEST]
        assert set(extra).isdisjoint(fit) and set(t.files) == set(map(str, extra))
        y = {**{q: y[q] for q in fit}, **{q: t[str(q)] for q in extra}}; mask = {**mask, **{q: np.full(len(y[q]), .5) for q in extra}}; fit = [*fit, *extra]
    lens = np.array([len(y[r]) for r in fit]); offs = np.cumsum(np.r_[0, lens[:-1]])
    e = torch.cat([E[r] for r in fit]); x = torch.cat([(FEAT if frozen else W)[r] for r in fit]).to(DEV)
    yy, mm = (torch.from_numpy(np.concatenate([d[r] for r in fit]).astype(np.float32)).to(DEV) for d in (y, mask)); y = truth
    L, B, ep = (256, 64, a.frozen_epochs) if frozen else (240, 16, a.epochs)
    steps = int(lens.sum()) // (B * L) * ep; span = torch.arange(L, device=DEV)
    g = groups(net, a.lr if pre else 3e-4, .75 if pre else 1.)
    opt = torch.optim.AdamW(g, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[q['lr'] for q in g], total_steps=steps, pct_start=.1)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=DEV), reduction='none')
    net.train()
    for _ in range(steps):
        c = rng.choice(len(fit), size=B, p=lens / lens.sum())
        i = torch.from_numpy(offs[c] + rng.integers(0, lens[c] - L + 1)).to(DEV)[:, None] + span
        if frozen:
            tok = x[i].float()
        else:
            with amp():
                tok = encode_views(net.vit, x[i].reshape(B * L // WIN, WIN, HZ, 9), True, (), views(name)).reshape(B, L, -1)
        loss = (lossf(net(tok.float(), e[i].float()), yy[i]) * mm[i]).sum() / mm[i].sum().clamp(min=1)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sched.step()
    out = {str(r): predict(net, FEAT[r].to(DEV) if frozen else night_tokens(net.vit, W[r], (), views(name)), E[r]) for r in [*fold['calibration'], *fold['validation'], *T.TEST] if r in E}
    assert all(np.isfinite(v).all() for v in out.values())
    ev = fold['calibration'] or fold['validation']
    meta = dict(model=name, seed=seed, seed_idx=s_idx, protocol=proto, fold=fold, pos_weight=pw, batch=B, L=L, epochs=ep, steps=steps, lr=a.lr, pseudo=bool(a.pseudo),
                params=sum(p.numel() for p in net.parameters()), last_loss=float(loss.item()), ap_on='calibration' if fold['calibration'] else 'validation',
                ap=float(average_precision_score(np.concatenate([y[r] for r in ev]), np.concatenate([out[str(r)] for r in ev]))),
                runtime_seconds=round(time.time() - t0, 1), torch=torch.__version__, device=torch.cuda.get_device_name() if DEV == 'cuda' else DEV,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    np.savez(path.with_suffix('.npz'), **out); path.write_text(json.dumps(meta))
    print(proto, fold['fold'], name, s_idx, meta['runtime_seconds'], 's', meta['ap_on'], 'AP', round(meta['ap'], 4), 'loss', round(meta['last_loss'], 4), flush=True)


def main():
    p = argparse.ArgumentParser()
    for k in ('data', 'weights', 'out'):
        p.add_argument(k, type=Path)
    p.add_argument('--models', default='osf_frozen_tcn,osf_frozen_fuse,osf_ft_tcn,osf_ft_fuse'); p.add_argument('--protocols', default='v1,lono,cv10')
    p.add_argument('--seeds', default='0-4'); p.add_argument('--folds', default=''); p.add_argument('--tag', default='')
    p.add_argument('--pseudo', type=Path); p.add_argument('--feats', type=Path, help='saved Hypnos vectors, one file per night'); p.add_argument('--lr', type=float, default=5e-5); p.add_argument('--epochs', type=int, default=10); p.add_argument('--frozen-epochs', type=int, default=32)
    a = p.parse_args(); names = a.models.split(','); lo, hi = (a.seeds.split('-') * 2)[:2]
    torch.backends.cuda.matmul.allow_tf32 = True
    y = {r: np.load(a.data / f'target_{r}.npy').astype(np.int8) for r in T.NIGHTS}
    W, E, FEAT = {}, {}, {}
    vit = load_vit(a.weights) if any(MODELS[n][0] for n in names) and not a.feats else None
    assert bool(a.feats) == names[0].startswith('hyp') and len({views(n) for n in names}) == 1
    if vit is not None:  # our faster attention must equal the authors' code
        q = layout(torch.randn(2, WIN, HZ, 9, device=DEV), False); vit.eval()
        with torch.no_grad():
            u = encode(vit, q); Attention.forward = ORIGINAL; v = vit.forward_encoding(q)[1]; Attention.forward = sdpa
        d = float((u - torch.cat([v[:, :WIN], v[:, 2 * WIN:]], -1)).abs().max()); print('attention check, max difference', d, flush=True); assert d < 1e-2
    for r in [*T.NIGHTS, *T.TEST]:
        e = np.load(a.data / f'enriched_v1_{r}.npy'); E[r] = torch.from_numpy(T.inputs(e, (15,)).astype(np.float16)).to(DEV)
        W[r] = waves(np.load(a.data / f'raw100_{r}.npy'), len(e)); assert len(W[r]) == len(e)
        if vit is not None or a.feats:
            f = torch.from_numpy(np.load(a.feats / f'hyp_{r}.npy')).to(DEV).float() if a.feats else night_tokens(vit, W[r], (6, 12), views(names[0]), 'cpu'); assert len(f) == len(e); FEAT[r] = ((f - f.mean(0)) / (f.std(0) + 1e-5)).clamp(-10, 10).half().to('cpu' if len(views(names[0])) > 1 else DEV)  # two-pass vectors of 15 nights fill a small slice
    del vit
    print(DEV, 'ready', flush=True)
    for s in range(int(lo), int(hi) + 1):
        for proto in a.protocols.split(','):
            cfg = json.loads((T.ROOT / 'configs' / {'v1': 'cv.json', 'lono': 'lono_v1.json', 'cv10': 'cv10_v1.json'}[proto]).read_text())
            for fold in cfg['folds']:
                if a.folds and str(fold['fold']) not in a.folds.split(','):
                    continue
                for m in names:
                    d = a.out / f"{proto}_fold{fold['fold']}"; d.mkdir(parents=True, exist_ok=True); path = d / f'{m}{a.tag}_s{s}.json'
                    try:
                        path.with_suffix('.claim').touch(exist_ok=False)
                    except FileExistsError:
                        continue
                    mask = {r: np.ones(len(y[r]), bool) for r in fold['fit']}
                    if proto == 'v1':
                        n = sum(len(y[r]) for r in fold['fit']); full = np.zeros(n, bool)
                        full[np.random.default_rng(cfg['seed'] + fold['fold']).choice(n, min(60000, n), replace=False)] = True
                        mask = dict(zip(fold['fit'], np.split(full, np.cumsum([len(y[r]) for r in fold['fit']])[:-1])))
                    train(m, s, proto, cfg, fold, W, E, FEAT, y, mask, path, a)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
