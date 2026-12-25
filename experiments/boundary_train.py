"""Approach 44, step 2: second-pass start/end corrector. Usage: boundary_train.py DATA_DIR BASE_DIR OUT_DIR [--protocols ..] [--seeds 0-4] [--smoke]
Per fold and seed: train a night-long detector on fit nights, then fine-tune it to correct the start and end of one proposed event.
Arms: tcn_ft, gru_ft (pretrained detector), tcn_scratch (same corrector, random start). Fit nights only; proposals in training are true events with simulated errors."""
import doctors_train as T
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

L, HALF, REACH = 128, 64, 15  # crop seconds; start and end may move at most REACH seconds outside the proposal
FT_STEPS, FT_BATCH = 400, 128
ARMS = {'tcn_ft': ('tcn', True), 'gru_ft': ('gru', True), 'tcn_scratch': ('tcn', False)}


class Net(nn.Module):
    """Approach 42 fused encoder (4 Hz + 1 Hz, channel dropout .15) with a detection output and proposal-conditioned start/end outputs."""
    def __init__(self, kind, p=None, w=64):
        super().__init__()
        p = .2 if p is None else p
        self.kind, c = kind, 2 * w + 6
        self.enc = T.Fuse(lambda a, b: nn.Identity(), p, aug=.15)
        if kind == 'tcn':
            self.inp, self.body, d = nn.Linear(c, w), nn.Sequential(*[T.Block(w, 2 ** i, p) for i in range(7)]), w
        else:
            self.inp, self.body, d = nn.Sequential(nn.Linear(c, w), nn.GELU(), nn.Dropout(p)), nn.GRU(w, w, 2, batch_first=True, bidirectional=True, dropout=p), 2 * w
        self.det, self.prop, self.edge = nn.Linear(d, 1), nn.Linear(3, w), nn.Linear(d, 2)
        nn.init.zeros_(self.prop.weight); nn.init.zeros_(self.prop.bias)

    def hidden(self, x, prop=None):
        h = self.inp(self.enc(x))
        if prop is not None:
            h = h + self.prop(prop)
        return self.body(h.transpose(1, 2)).transpose(1, 2) if self.kind == 'tcn' else self.body(h)[0]

    def forward(self, x):
        return self.det(self.hidden(x)).squeeze(-1)

    def edges(self, x, a, b):
        """a, b: proposal start and end (exclusive) inside the crop. Returns log P(start = t), log P(last second = t)."""
        t = torch.arange(L, device=x.device)[None]; a, b = a[:, None], b[:, None]
        prop = torch.stack([((t >= a) & (t < b)).float(), ((t - a) / 8).clamp(-3, 3), ((t - b + 1) / 8).clamp(-3, 3)], -1)
        z = self.edge(self.hidden(x, prop)).masked_fill(~((t >= a - REACH) & (t < b + REACH))[..., None], -1e4)
        return F.log_softmax(z.float(), 1).unbind(-1)


def inside(ls, le):
    """P(start <= t) * P(last second >= t)."""
    return ls.exp().cumsum(1).clamp(0, 1) * le.exp().flip(1).cumsum(1).flip(1).clamp(0, 1)


def simulate(a, b, rng):
    """First-pass errors, fixed before any score: 80% small shifts of each edge, 10% only a fragment found, 10% one side far too long."""
    u = rng.random()
    if u < .8:
        d = np.clip(np.round(rng.laplace(0, 2, 2)), -8, 8).astype(int); p, q = a + d[0], b + d[1]
    elif u < .9:
        p = rng.integers(a, b); q = rng.integers(p + 1, b + 1)
    else:
        e = rng.integers(5, 11); p, q = (a - e, b) if rng.random() < .5 else (a, b + e)
    return (p, q) if q > p else ((a + b) // 2, (a + b) // 2 + 1)


def crop(x, off, n, centre):
    i = (torch.as_tensor(centre, device=T.DEV)[:, None] - HALF + torch.arange(L, device=T.DEV))
    return T.to_float(x[off[:, None] + i.clamp(min=0).minimum(n[:, None] - 1)])


def pretrain(net, fit, x, yy, mm, lens, offs, pw, rng, steps):
    WL, B = 256, 64
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=.1)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=T.DEV), reduction='none'); span = torch.arange(WL, device=T.DEV)
    net.train()
    for _ in range(steps):
        k = rng.choice(len(fit), size=B, p=lens / lens.sum()); s = offs[k] + rng.integers(0, lens[k] - WL + 1)
        i = torch.from_numpy(s).to(T.DEV)[:, None] + span
        loss = (lossf(net(T.to_float(x[i])), yy[i]) * mm[i]).sum() / mm[i].sum().clamp(min=1)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()


def finetune(net, ev, x, offs, lens, rng, lr, steps):
    """ev: list of (fit index, start, end) of labelled events."""
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=.1)
    ev = np.array(ev); t = torch.arange(L, device=T.DEV)[None]; g = lambda v: torch.as_tensor(np.asarray(v), device=T.DEV)
    net.train()
    for _ in range(steps):
        e = ev[rng.integers(0, len(ev), FT_BATCH)]
        p = np.array([simulate(a, b, rng) for _, a, b in e])
        c = p.sum(1) // 2 + rng.integers(-16, 17, len(e))
        a, b, sa, sb = (g(v - c + HALF) for v in (p[:, 0], p[:, 1], e[:, 1], e[:, 2]))
        ls, le = net.edges(crop(x, g(offs[e[:, 0]]), g(lens[e[:, 0]]), c), a, b)
        q = inside(ls, le).clamp(1e-5, 1 - 1e-5); y = ((t >= sa[:, None]) & (t < sb[:, None])).float()
        near = ((t >= torch.minimum(a, sa)[:, None] - 8) & (t < torch.maximum(b, sb)[:, None] + 8)).float()
        loss = F.nll_loss(ls, sa) + F.nll_loss(le, sb - 1) + ((F.binary_cross_entropy(q, y, reduction='none') * near).sum(1)).mean() / 4
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()
    return float(loss.detach())


@torch.no_grad()
def correct(net, x, props):
    """Two passes: the second is given the first one's most likely start and end. Returns P x 2 passes x 2 edges x L (float16) and crop starts."""
    net.eval()
    if not props:
        return np.zeros((0, 2, 2, L), np.float16), np.zeros(0, int)
    p = np.array(props); c = p.sum(1) // 2; g = lambda v: torch.as_tensor(np.asarray(v), device=T.DEV)
    X = crop(x, g(np.zeros(len(p), int)), g(np.full(len(p), len(x))), c); a, b = g(p[:, 0] - c + HALF).clamp(0, L - 1), g(p[:, 1] - c + HALF).clamp(1, L)
    out = []
    for _ in range(2):
        ls, le = net.edges(X, a, b); out.append(torch.stack([ls.exp(), le.exp()], 1))
        a = ls.argmax(1); b = torch.maximum(le.argmax(1) + 1, a + 1)
    return torch.stack(out, 1).half().cpu().numpy(), c - HALF


def main():
    q = argparse.ArgumentParser(); q.add_argument('data', type=Path); q.add_argument('base', type=Path); q.add_argument('out', type=Path)
    q.add_argument('--protocols', default='v1,lono,cv10'); q.add_argument('--seeds', default='0-4'); q.add_argument('--smoke', action='store_true'); q = q.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    props = json.loads((q.base / 'proposals.json').read_text())
    y = {r: np.load(q.data / f'target_{r}.npy').astype(np.int8) for r in T.NIGHTS}; X = {}
    for r in [*T.NIGHTS, *T.TEST]:
        e, v = np.load(q.data / f'enriched_v1_{r}.npy'), np.load(q.data / f'sub4_{r}.npy')
        X[r] = torch.from_numpy(np.concatenate([v.reshape(len(e), 768) / 32, T.inputs(e, (15,))], 1).astype(np.float16)).to(T.DEV)
    runs = lambda v: np.flatnonzero(np.diff(np.r_[0, v, 0])).reshape(-1, 2)
    lo, hi = (q.seeds.split('-') * 2)[:2]
    for s in range(int(lo), int(hi) + 1):
        for proto in q.protocols.split(','):
            cfg = json.loads((T.ROOT / 'configs' / {'v1': 'cv.json', 'lono': 'lono_v1.json', 'cv10': 'cv10_v1.json'}[proto]).read_text())
            for fold in cfg['folds']:
                d = q.out / f"{proto}_fold{fold['fold']}"; d.mkdir(parents=True, exist_ok=True)
                try:
                    (d / f's{s}.claim').touch(exist_ok=False)
                except FileExistsError:
                    continue
                t0 = time.time(); fit = fold['fit']; lens = np.array([len(y[r]) for r in fit]); offs = np.cumsum(np.r_[0, lens[:-1]]); Ym = np.concatenate([y[r] for r in fit])
                mask = np.ones(len(Ym), bool)
                if proto == 'v1':  # shared 60,000 V1 fit seconds; an event is used only if its first and last seconds were sampled
                    mask[:] = False; mask[np.random.default_rng(cfg['seed'] + fold['fold']).choice(len(Ym), 60000, replace=False)] = True
                ev = [(i, a, b) for i, r in enumerate(fit) for a, b in runs(y[r]) if mask[offs[i] + a] and mask[offs[i] + b - 1]]
                x = torch.cat([X[r] for r in fit]); yy, mm = (torch.from_numpy(v.astype(np.float32)).to(T.DEV) for v in (Ym, mask))
                ym = Ym[mask]; pw = float(np.sqrt((ym == 0).sum() / (ym == 1).sum()))
                steps = int(lens.sum()) // T.TOKENS * T.EPOCHS; nights = [*fold['calibration'], *fold['validation'], *T.TEST]; res, info = {}, {}
                if q.smoke:
                    steps = 5
                for j, (arm, (kind, pre)) in enumerate(ARMS.items()):
                    seed = 1000 * (cfg['seed'] + fold['fold']) + 100 * j + s; torch.manual_seed(seed); rng = np.random.default_rng(seed); net = Net(kind).to(T.DEV)
                    if pre:
                        pretrain(net, fit, x, yy, mm, lens, offs, pw, rng, steps)
                    loss = finetune(net, ev, x, offs, lens, rng, 3e-4 if pre else 1e-3, 5 if q.smoke else FT_STEPS * (1 if pre else 2)); info[arm] = dict(seed=seed, last_loss=loss)
                    for r in nights:
                        k = f'test|{r}' if r in T.TEST else f"{proto}|{fold['fold']}|{r}"
                        if r in T.TEST and proto != 'cv10':
                            continue
                        res[f'{arm}|{r}'], res[f'at|{r}'] = correct(net, X[r], props[k])
                        assert np.isfinite(res[f'{arm}|{r}']).all()
                        if proto == 'cv10' and r not in T.TEST:  # proposals under the final fit's shared threshold
                            res[f'{arm}|final{r}'], res[f'at|final{r}'] = correct(net, X[r], props[f'final|{r}'])
                np.savez_compressed(d / f's{s}.npz', **res)
                (d / f's{s}.json').write_text(json.dumps(dict(protocol=proto, fold=fold, seed_idx=s, events=len(ev), pos_weight=pw, pretrain_steps=steps, arms=info, runtime_seconds=round(time.time() - t0, 1),
                                                              torch=torch.__version__, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())))
                print(proto, fold['fold'], s, len(ev), 'events', {a: round(v['last_loss'], 3) for a, v in info.items()}, round(time.time() - t0, 1), 's', flush=True)
                if q.smoke:
                    return
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
