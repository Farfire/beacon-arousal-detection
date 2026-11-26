"""Train a learned frequency encoder and offline temporal segmenter on Beacon V1."""
import argparse
from itertools import product
from pathlib import Path
import json
from time import perf_counter

from extended_grid import CONFIG, dump
from extended_replay import margins, references
from channel_fusion import robust_cut
from temporal_queue import labels, make_chunks, samples, training_batch, validate_scores

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

FREQS=35
CHANNELS=12
SPEC=FREQS*CHANNELS
DILATIONS=(1,2,4,8,16)
MARGIN=32
BATCH=12
EPOCHS=16
VARIANTS=list(product(("spec","hybrid"),(32,64),("bce","focal_dice")))


class TemporalUnit(nn.Module):
    def __init__(self,channels,d):
        super().__init__()
        self.layer=nn.LayerNorm(channels)
        self.d=d
        self.kernel=nn.Parameter(torch.full((3,channels),1/3))
        self.mix=nn.Linear(channels,channels)
        self.dropout=nn.Dropout(.10)

    def forward(self,x):
        z=self.layer(x)
        d=self.d
        q=F.pad(z,(0,0,d,d))
        n=z.shape[1]
        v=q[:,:n]*self.kernel[0]+z*self.kernel[1]+q[:,2*d:2*d+n]*self.kernel[2]
        return x+self.dropout(F.silu(self.mix(v)))


class Detector(nn.Module):
    def __init__(self,extras,width):
        super().__init__()
        self.frequency=nn.Sequential(nn.Conv1d(12,24,5,stride=2,padding=2),nn.SiLU(),
                        nn.Conv1d(24,32,5,stride=2,padding=2),nn.SiLU(),nn.Flatten())
        self.project=nn.Sequential(nn.Linear(9*32+extras,width),nn.LayerNorm(width),nn.SiLU())
        self.blocks=nn.Sequential(*(TemporalUnit(width,d) for d in DILATIONS))
        self.out=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,3))

    def forward(self,x):
        b,t,_=x.shape
        raw=x[...,:SPEC].reshape(b*t,CHANNELS,FREQS)
        frequency=self.frequency(raw).reshape(b,t,-1)
        sequence=self.project(torch.cat((frequency,x[...,SPEC:]),dim=-1))
        return self.out(self.blocks(sequence))


def input_banks(args,y):
    hyp=pd.read_csv(args.data/"hypnograms.csv")
    spectra={}
    rich={}
    for r,t in y.items():
        power=np.load(args.psd/f"psd_{r}.npy",mmap_mode="r")[...,1:36]
        assert power.shape==(len(t),12,35)
        db=10*np.log10(np.maximum(power,1e-12)).reshape(len(t),-1)
        h=hyp[hyp.record==r]
        state=h.stage.to_numpy()[np.searchsorted(h.start_s,np.arange(len(t)),side="right")-1]
        stages=state[:,None]==np.arange(-1,5)
        spectra[r]=np.column_stack((db,stages)).astype(np.float32)
        x=np.load(args.contrast/f"contrast_features_night{r}.npy",mmap_mode="r")
        assert x.shape==(len(t),646)
        rich[r]=x
    return spectra,rich


def objective(logits,y,allowed,w,mode):
    p=logits[...,0].sigmoid()
    t=y[...,0]
    core=F.binary_cross_entropy_with_logits(logits[...,0],t,pos_weight=w[0],reduction="none")
    if mode=="focal_dice":
        correctness=torch.where(t>0,p,1-p)
        core=core*(1-correctness).square()
    a=allowed[...,0]
    loss=(a*core).sum()/a.sum().clamp_min(1)
    if mode=="focal_dice":
        dice=1-(2*(a*t*p).sum()+1)/((a*(p+t)).sum()+1)
        loss+=.18*dice
    aux=F.binary_cross_entropy_with_logits(logits[...,1:],y[...,1:],pos_weight=w[1:],reduction="none")
    return loss+.2*(aux*allowed[...,1,None]).sum()/(2*allowed[...,1].sum().clamp_min(1))


def make_indices(x,y,m):
    left,target,allowed,trim=make_chunks(x,y,m,MARGIN)
    desc=np.column_stack((left,left[:,-1:]+np.arange(1,MARGIN+1)))
    valid=[]
    for i,(r,_) in enumerate(trim):
        if left[i,-1]==len(y[r])-1:
            valid.append(int(np.flatnonzero(left[i]==len(y[r])-1)[0])+1)
        else:
            # All left indices are real, but right context can touch the end of the night.
            valid.append(int((desc[i]<len(y[r])).sum()))
        desc[i]=desc[i].clip(0,len(y[r])-1)
    return desc,target,allowed,trim,valid


def train(net,x,y,m,seed,mode,device,name,fold):
    ids,target,allowed,trim,valid=make_indices(x,y,m)
    pos=target[...,0][allowed[...,0]].sum()
    aux=(target[...,1:]*allowed[...,1,None]).sum((0,1))
    w=torch.tensor([np.sqrt((60000-pos)/pos),*np.minimum(30,np.sqrt(
                   allowed[...,1].sum()/np.maximum(aux,1)))],dtype=torch.float32,device=device)
    optim=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=EPOCHS,eta_min=.0003)
    rng=np.random.default_rng(seed)
    losses=[]
    for ep in range(EPOCHS):
        net.train()
        order=rng.permutation(len(ids))
        history=[]
        started=perf_counter()
        for a in range(0,len(order),BATCH):
            ix=order[a:a+BATCH]
            inp=training_batch(x,ids,ix,trim)
            for j,i in enumerate(ix):
                inp[j,valid[i]:]=0
            pred=net(inp.to(device))[:,MARGIN:-MARGIN]
            loss=objective(pred,torch.from_numpy(target[ix]).to(device,torch.float32),
                        torch.from_numpy(allowed[ix]).to(device),w,mode)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
            optim.step()
            history.append(loss.detach().item())
        schedule.step()
        losses.append(dict(epoch=ep+1,loss=float(np.mean(history)),elapsed_s=perf_counter()-started,
                           next_lr=schedule.get_last_lr()[0]))
        if ep in (0,3,7,11,15):
            print(name,"fold",fold,"epoch",ep+1,round(losses[-1]["loss"],5),
                  round(losses[-1]["elapsed_s"],2),flush=True)
    return losses


def infer(net,x,device,chunk=4096):
    x=np.pad(x,((MARGIN,MARGIN),(0,0)))
    n=len(x)-2*MARGIN
    out=[]
    with torch.inference_mode():
        for start in range(0,n,chunk):
            end=min(start+chunk,n)
            p=net(torch.from_numpy(x[start:end+2*MARGIN])[None].to(device))[0,MARGIN:-MARGIN,0]
            out.append(p.sigmoid().cpu().numpy())
    return np.concatenate(out)


def verify_blocks(net,n,device):
    x=np.random.default_rng(5).normal(size=(358,n)).astype(np.float32)
    assert np.allclose(infer(net,x,device,chunk=96),infer(net,x,device,chunk=2000),atol=7e-6,rtol=2e-5)


def learn(args,y,spec,rich,reference,variant):
    view,width,mode=variant
    name=f"tf_{view}_{width}_{mode}"
    out=args.out/"spectrogram"
    out.mkdir(exist_ok=True,parents=True)
    scores={}
    meta=[]
    cores=spec if view=="spec" else {r:np.column_stack([x,rich[r]]) for r,x in spec.items()}
    for f in CONFIG["folds"]:
        k=f["fold"]
        d=out/f"{name}_fold{k}.npz"
        j=out/f"{name}_fold{k}.json"
        if d.exists() and j.exists():
            with np.load(d) as saved:
                scores[k]={int(r):saved[r] for r in saved.files}
            meta.append(json.loads(j.read_text()))
            continue
        started=perf_counter()
        masks,seed,sha=samples(y,f)
        assert sum(m.sum() for m in masks.values())==60000
        torch.manual_seed(seed)
        rows=np.concatenate([cores[r][m] for r,m in masks.items()])
        mean=rows.mean(0,dtype=np.float64)
        std=np.maximum(rows.std(0,dtype=np.float64),.05)
        selected=f["fit"]+f["calibration"]+f["validation"]
        x={r:np.clip((cores[r]-mean)/std,-12,12).astype(np.float32) for r in selected}
        net=Detector(len(mean)-SPEC,width).to(args.device)
        hist=train(net,x,y,masks,seed,mode,args.device,name,k)
        net.eval()
        verify_blocks(net,len(mean),args.device)
        scores[k]={r:infer(net,x[r],args.device) for r in f["calibration"]+f["validation"]}
        tmp=d.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,**{str(r):s for r,s in scores[k].items()})
        tmp.replace(d)
        record=dict(fold=k,seed=seed,fit_sample_sha256=sha,n_fit=60000,epochs=hist,
                    elapsed_s=perf_counter()-started,checkpoint_equivalence=True)
        dump(j,record)
        meta.append(record)
        torch.save(dict(model={n:v.cpu() for n,v in net.state_dict().items()},mean=mean,std=std),
                   out/f"{name}_fold{k}.pt")
        print(name,"checkpoint",k,round(record["elapsed_s"],1),flush=True)
    settings=dict(variant=variant,fit=meta,architecture="2 freq convolutions, symmetric temporal taps",
                  readout="primary arousal head",lookahead_s=31,offline_input=view=="hybrid",
                  torch=torch.__version__,device=args.device)
    for label,bank in (("single",scores),("blend",{k:{r:.75*reference[k][r]+.25*v for r,v in s.items()}
                                                   for k,s in scores.items()})):
        center,cuts=margins(bank,y,robust_cut)
        validate_scores(name+"_"+label,center,y,args.out,dict(settings,cutoffs=cuts,weights=label),fixed_cutoff=0)


def main():
    p=argparse.ArgumentParser()
    for key in ("data","psd","contrast","out","queue","channel"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--device",choices=("cpu","mps"),default="mps")
    p.add_argument("--variants",nargs="+",type=int,choices=range(len(VARIANTS)),default=range(len(VARIANTS)))
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    y=labels(args.data)
    b=references(args,y)["queue"]
    spec,rich=input_banks(args,y)
    for i in args.variants:
        learn(args,y,spec,rich,b,VARIANTS[i])


if __name__=="__main__":
    main()
