"""Causal spectral encoder with reusable temporal state and V1 evaluation."""
import argparse
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import platform
import time

for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[env] = "2"

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from beacon.evaluation import CONFIG, calibrate, metrics

DILATIONS = (1, 2, 4, 8, 16)
BLOCK = 160
BATCH = 16
WIDTH = 64
RICH_FEATURES = "contrast_features_night{}.npy"
VARIANTS = {
    "pointwise": ("spectral", True, (), False),
    "causal": ("spectral", False, DILATIONS, False),
    "causal_stage": ("spectral", True, DILATIONS, False),
    "causal_boundaries": ("spectral", True, DILATIONS, True),
    "offline_rich": ("rich", False, DILATIONS, True),
}
BANDS = ((1,4), (4,8), (8,12), (12,16), (16,25), (25,35))


def intervals(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def event_stats(y, pred):
    true, alerts = intervals(y), intervals(pred)
    edges = []
    overlap = np.zeros(len(true), dtype=int)
    for i, (a,b) in enumerate(true):
        for j in range(np.searchsorted(alerts[:,1],a,side="right"),np.searchsorted(alerts[:,0],b)):
            c,d = alerts[j]
            hit = min(b,d)-max(a,c)
            overlap[i] += hit
            iou = hit/(max(b,d)-min(a,c))
            if iou >= .1:
                edges.append((-iou,i,j))
    matched_true, matched_alerts = set(), set()
    start, stop = [], []
    for _,i,j in sorted(edges):
        if i not in matched_true and j not in matched_alerts:
            matched_true.add(i)
            matched_alerts.add(j)
            start.append(int(alerts[j,0]-true[i,0]))
            stop.append(int(alerts[j,1]-true[i,1]))
    short = np.diff(true,axis=1)[:,0] <= 5
    return dict(truth=len(true), matched=len(start), alerts=len(alerts), misses=int((overlap==0).sum()),
                short_truth=int(short.sum()), short_misses=int((short & (overlap==0)).sum()),
                start=start, stop=stop)


def stats(frame):
    y,pred = frame.target.to_numpy(),frame.prediction.to_numpy()
    nights = [event_stats(g.target.to_numpy(),g.prediction.to_numpy()) for _,g in frame.groupby("record")]
    out = metrics(y,pred,frame.score.to_numpy())
    out["accuracy"] = float(np.mean(y==pred))
    for key in ("truth","matched","alerts","misses","short_truth","short_misses"):
        out[key] = sum(n[key] for n in nights)
    out["false_alerts_per_hour"] = 3600*(out["alerts"]-out["matched"])/len(y)
    for field in ("start","stop"):
        errors = [i for n in nights for i in n[field]]
        out[field+"_errors_s"] = ({
            "median_abs":float(np.median(abs(np.array(errors)))),
            "p90_abs":float(np.quantile(abs(np.array(errors)),.9)),
            "signed_median":float(np.median(errors)),
        } if errors else None)
    return out


def validate_scores(name, fold_scores, ys, out, parameters, *, fixed_cutoff=None):
    folds, frames = [], []
    for fold in CONFIG["folds"]:
        scores = fold_scores[fold["fold"]]
        cs = np.concatenate([np.asarray(scores[r],dtype=np.float64) for r in fold["calibration"]])
        cy = np.concatenate([ys[r] for r in fold["calibration"]])
        cutoff = calibrate(cy,cs) if fixed_cutoff is None else fixed_cutoff
        parts = []
        for r in fold["validation"]:
            s = np.asarray(scores[r],dtype=np.float64)
            assert np.isfinite(s).all() and len(s)==len(ys[r])
            parts.append(pd.DataFrame(dict(record=r, second=np.arange(len(s)),fold=fold["fold"],
                               target=ys[r], score=s, prediction=(s>=cutoff).astype(np.int8),threshold=cutoff)))
        ff = pd.concat(parts)
        frames.append(ff)
        cal_p = cs >= cutoff
        folds.append({**fold,"cutoff":cutoff,"calibration":metrics(cy,cal_p,cs),**stats(ff)})
    frame = pd.concat(frames).sort_values(["record","second"])
    assert len(frame)==sum(map(len,ys.values())) and not frame.duplicated(["record","second"]).any()
    frame.to_csv(out/f"{name}_predictions.csv",index=False)
    result = dict(name=name, params=parameters, folds=folds, pooled=stats(frame),
                   per_night={str(r):stats(g) for r,g in frame.groupby("record")})
    (out/f"{name}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(name,"F1",round(result["pooled"]["f1"],6),flush=True)
    return result


def labels(data):
    y = {}
    supplied = pd.read_csv(data/"targets_train.csv")
    recs = pd.read_csv(data/"recordings.csv").set_index("record")
    channels = pd.read_csv(data/"channels.csv")
    assert list(channels["index"])==list(range(12))
    assert len(recs)==15 and (recs.sample_rate==250).all()
    sample = pd.read_csv(data/"sample.csv")
    ids = np.concatenate([r*100000+np.arange(recs.at[r,"duration_s"]) for r in range(10,15)])
    assert np.array_equal(ids,sample.identifier)
    for r in range(10):
        y[r] = np.load(data/f"target_{r}.npy").astype(np.int8)
        t = supplied[supplied.record==r]
        assert len(y[r])==recs.at[r,"duration_s"]
        assert np.array_equal(t.target,y[r]) and np.array_equal(t.identifier,r*100000+np.arange(len(y[r])))
    return y


def spectral(psd):
    power = np.stack([psd[...,lo:hi].sum(axis=-1) for lo,hi in BANDS],axis=-1)
    db = 10*np.log10(np.maximum(power,1e-12))
    relative = db-10*np.log10(np.maximum(power.sum(axis=-1,keepdims=True),1e-12))
    i = np.arange(len(db))
    a,b = np.maximum(i-32,0),np.maximum(i-2,1)
    cs = np.r_[np.zeros_like(db[:1],dtype=np.float64),np.cumsum(db,axis=0,dtype=np.float64)]
    residual = db-(cs[b]-cs[a])/(b-a)[:,None,None]
    residual[:3] = 0
    return np.column_stack([v.reshape(len(db),-1) for v in (db,relative,residual)]).astype(np.float32)


def inputs(args, ys, mode, stages):
    hyp = pd.read_csv(args.data/"hypnograms.csv")
    out = {}
    for r,y in ys.items():
        if mode=="rich":
            x = np.load(args.contrast/RICH_FEATURES.format(r),mmap_mode="r")
            assert x.shape==(len(y),646)
        else:
            x = spectral(np.load(args.psd/f"psd_{r}.npy",mmap_mode="r")[...,:36])
        if stages:
            h = hyp[hyp.record==r]
            s = h.stage.to_numpy()[np.searchsorted(h.start_s,np.arange(len(x)),side="right")-1]
            x = np.column_stack([x,s[:,None]==np.arange(-1,5)])
        assert len(y)==len(x) and np.isfinite(x).all()
        out[r] = x.astype(np.float32,copy=False)
    return out


class TemporalBlock(nn.Module):
    def __init__(self, width, dilation, dropout=0):
        super().__init__()
        self.dilation = dilation
        self.norm = nn.LayerNorm(width)
        self.tap = nn.Parameter(torch.full((3,width),1/3))
        self.mix = nn.Linear(width,width)
        self.dropout = nn.Dropout(dropout)

    def combine(self, z, prev, older):
        value = z*self.tap[0]+prev*self.tap[1]+older*self.tap[2]
        return F.silu(self.mix(value))

    def forward(self, x):
        z = self.norm(x)
        d = self.dilation
        padded = F.pad(z,(0,0,2*d,0))
        return x+self.dropout(self.combine(z,padded[:,d:d+z.shape[1]],padded[:,:z.shape[1]]))

    def step(self,x,memory):
        z = self.norm(x)
        d = self.dilation
        prev = memory[-d] if len(memory)>=d else torch.zeros_like(z)
        older = memory[0] if len(memory)==2*d else torch.zeros_like(z)
        memory.append(z)
        return x+self.combine(z,prev,older)


class QueueNet(nn.Module):
    def __init__(self, inputs, dilations, boundaries, dropout=0):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(inputs,WIDTH),nn.LayerNorm(WIDTH),nn.SiLU(),nn.Dropout(dropout))
        self.blocks = nn.ModuleList(TemporalBlock(WIDTH,d,dropout) for d in dilations)
        self.depth = 2*sum(dilations)
        self.head = nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,3 if boundaries else 1))

    def forward(self,x):
        x = self.project(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x)

    def state(self):
        return [deque(maxlen=2*b.dilation) for b in self.blocks]

    def step(self,x,state):
        x = self.project(x)
        for block,memory in zip(self.blocks,state,strict=True):
            x = block.step(x,memory)
        return self.head(x)


def samples(ys, fold):
    fit = fold["fit"]
    counts = np.array([len(ys[r]) for r in fit])
    offsets = np.r_[0,np.cumsum(counts)]
    seed = CONFIG["seed"]+fold["fold"]
    sel = np.random.default_rng(seed).choice(offsets[-1],CONFIG["max_fit_seconds"],replace=False)
    masks = {}
    for r,a,b in zip(fit,offsets[:-1],offsets[1:],strict=True):
        mask = np.zeros(b-a,dtype=bool)
        mask[sel[(sel>=a)&(sel<b)]-a] = True
        masks[r] = mask
    return masks, seed, hashlib.sha256(sel.tobytes()).hexdigest()


def make_chunks(x, ys, masks, history):
    seq, gold, allowed, trim = [], [], [], []
    for r, mask in masks.items():
        y = ys[r]
        for a in range(0,len(mask),BLOCK):
            b = min(a+BLOCK,len(mask))
            if not mask[a:b].any():
                continue
            idx = np.arange(a-history,a+BLOCK)
            seq.append(np.maximum(idx,0).clip(0,len(mask)-1))
            prev = np.r_[False,y[:-1].astype(bool)]
            is_on = y.astype(bool)
            z = np.column_stack([y,is_on & ~prev,~is_on & prev])
            valid = mask & np.r_[False,mask[:-1]]
            gold.append(np.pad(z[a:b],((0,BLOCK-b+a),(0,0))))
            allowed.append(np.pad(np.column_stack([mask[a:b],valid[a:b]]),((0,BLOCK-b+a),(0,0))))
            trim.append((r, max(0,history-a)))
    return np.stack(seq),np.stack(gold),np.stack(allowed),trim


def training_batch(xs, idx, order, trim):
    # Pad left with the same standardized-zero frames used by reference inference.
    batch = np.stack([xs[trim[k][0]][idx[k]] for k in order])
    for i,k in enumerate(order):
        batch[i,:trim[k][1]] = 0
    return torch.from_numpy(batch)


def training_loss(logits, y, allowed, weights, auxiliary):
    core = F.binary_cross_entropy_with_logits(logits[...,0],y[...,0],pos_weight=weights[0],reduction="none")
    loss = (core*allowed[...,0]).sum()/allowed[...,0].sum().clamp(min=1)
    if auxiliary:
        aux = F.binary_cross_entropy_with_logits(logits[...,1:],y[...,1:],pos_weight=weights[1:],reduction="none")
        loss += .2*(aux*allowed[...,1,None]).sum()/(2*allowed[...,1].sum().clamp(min=1))
    return loss


def score_night(model,x):
    with torch.inference_mode():
        note = model(torch.from_numpy(x[:1]).unsqueeze(0))
        assert note.shape[1]==1
        padded = np.pad(x,((model.depth,0),(0,0)))
        blocks = []
        for a in range(0,len(x),4096):
            b = min(len(x),a+4096)
            p = model(torch.from_numpy(padded[a:b+model.depth]).unsqueeze(0))[0,model.depth:,0]
            blocks.append(p.sigmoid().numpy())
    return np.concatenate(blocks)


def stream_check(model,x):
    padded = np.pad(x,((model.depth,0),(0,0)))
    with torch.inference_mode():
        expected = score_night(model,x)
        state = model.state()
        timings, output = [], []
        for row in padded:
            started = time.perf_counter()
            value = model.step(torch.from_numpy(row[None]),state)[0,0].sigmoid().item()
            timings.append(time.perf_counter()-started)
            output.append(value)
        actual = np.array(output[model.depth:])
        assert np.allclose(expected,actual,atol=2e-6,rtol=1e-5)
        changed = x.copy()
        changed[len(x)//2:] += 3
        assert np.allclose(expected[:len(x)//2],score_night(model,changed)[:len(x)//2],atol=2e-6)
        return dict(max_abs=float(max(abs(expected-actual))),decisions=len(x),
                    median_ms=1000*float(np.median(timings[model.depth:])),
                    p95_ms=1000*float(np.quantile(timings[model.depth:],.95)))


def fit(net, xs, ys, masks, seed, epochs, auxiliary):
    idx, y, allowed, trim = make_chunks(xs,ys,masks,net.depth)
    positive = y[:,:,0][allowed[:,:,0]].sum()
    aux_positives = (y[:,:,1:]*allowed[:,:,1,None]).sum((0,1))
    weights = torch.tensor([min(12,np.sqrt((CONFIG["max_fit_seconds"]-positive)/positive)),
                            *np.minimum(30,np.sqrt(allowed[:,:,1].sum()/np.maximum(aux_positives,1)))],
                           dtype=torch.float32)
    optimizer = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0005)
    rng = np.random.default_rng(seed)
    loss_history = []
    for epoch in range(epochs):
        net.train()
        order = rng.permutation(len(idx))
        losses = []
        for a in range(0,len(order),BATCH):
            take = order[a:a+BATCH]
            x = training_batch(xs,idx,take,trim)
            target = torch.from_numpy(y[take]).float()
            mask = torch.from_numpy(allowed[take])
            logits = net(x)[:,net.depth:]
            loss = training_loss(logits,target,mask,weights,auxiliary)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.0,error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.detach().item())
        loss_history.append(float(np.mean(losses)))
        if epoch==0 or (epoch+1)%5==0 or epoch==epochs-1:
            print(f"epoch {epoch+1}/{epochs} loss={loss_history[-1]:.5f}",flush=True)
    return dict(positive=int(positive),boundary_positives=aux_positives.tolist(),
                positive_weights=weights.tolist(),loss=loss_history)


def frozen(contrast,ys):
    scores = {}
    for f in CONFIG["folds"]:
        k = f["fold"]
        scores[k] = {}
        for r in f["calibration"]+f["validation"]:
            with np.load(contrast/f"contrast_blend_fold{k}_night{r}.npz") as data:
                assert np.array_equal(ys[r],data["target"])
                scores[k][r] = data["score"]
    return scores


def arguments():
    cli = argparse.ArgumentParser()
    for name in ("data","psd","contrast","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--epochs",type=int,default=20)
    return cli


def main():
    cli = arguments()
    cli.add_argument("variant",choices=VARIANTS)
    cli.add_argument("--dropout",type=float,default=0)
    cli.add_argument("--run-name")
    cli.add_argument("--optimization-offset",type=int,default=0)
    args = cli.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True,exist_ok=True)
    model_kind, use_stages, dilations, auxiliary = VARIANTS[args.variant]
    name = args.run_name or args.variant
    if not 0 <= args.dropout < 1:
        cli.error("--dropout must be in [0,1)")
    ys = labels(args.data)
    xs = inputs(args,ys,model_kind,use_stages)
    scores, fit_info = {}, []
    started = time.perf_counter()
    for fold in CONFIG["folds"]:
        tick = time.perf_counter()
        k = fold["fold"]
        print(name,"fold",k,flush=True)
        masks,seed,sample_hash = samples(ys,fold)
        optimization_seed = seed+args.optimization_offset
        torch.manual_seed(optimization_seed)
        rows = np.concatenate([xs[r][mask] for r,mask in masks.items()])
        mean,std = rows.mean(0,dtype=np.float64),np.maximum(rows.std(0,dtype=np.float64),.05)
        bank = {r:np.clip((x-mean)/std,-12,12).astype(np.float32) for r,x in xs.items()}
        net = QueueNet(len(mean),dilations,auxiliary,args.dropout)
        fitted = fit(net,bank,ys,masks,optimization_seed,args.epochs,auxiliary)
        net.eval()
        tested = stream_check(net,bank[fold["calibration"][0]][:240])
        scores[k] = {r:score_night(net,bank[r]) for r in fold["calibration"]+fold["validation"]}
        torch.save(dict(weights=net.state_dict(),mean=mean,std=std),args.output/f"{name}_fold{k}.pt")
        fit_info.append(dict(fold=k,seed=seed,optimization_seed=optimization_seed,sample_hash=sample_hash,fit_rows=sum(m.sum().item() for m in masks.values()),
                             runtime_s=time.perf_counter()-tick,stream=tested,**fitted))
    params = dict(version="cv_v1", variant=args.variant, epochs=args.epochs, dropout=args.dropout, optimization_offset=args.optimization_offset, lr=.002, weight_decay=.0005,
                  batch=BATCH, block=BLOCK, width=WIDTH, dilation=dilations, history_s=2*sum(dilations),
                  rich_whole_night=model_kind=="rich", stages=use_stages, boundary_loss_weight=.2 if auxiliary else 0,
                  feature_kind=model_kind, features=next(iter(xs.values())).shape[1], band_hz=BANDS,
                  seconds_per_input=1, train_threads=2, timestamp_lookahead_s=0 if model_kind=="spectral" else None,
                  runtime_s=time.perf_counter()-started, fits=fit_info,
                  python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                  protocol_file_sha256=hashlib.sha256((Path(__file__).resolve().parents[1]/"configs/cv.json").read_bytes()).hexdigest(),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for k, nights in scores.items():
        for r, score in nights.items():
            np.savez_compressed(args.output/f"{name}_fold{k}_night{r}.npz",score=score)
    validate_scores(name,scores,ys,args.output,params)
    champion = frozen(args.contrast,ys)
    mixed = {k:{r:.5*s+.5*champion[k][r] for r,s in scores[k].items()} for k in scores}
    validate_scores(name+"_blend",mixed,ys,args.output,dict(base=params,weights=[.5,.5],offline=True))


if __name__=="__main__":
    main()
