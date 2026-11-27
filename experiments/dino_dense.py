"""Fit a per-time-column head on DINO patches rather than a crop-wide head."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from dino_adaptation import (
    ADAPT, BATCH, EPOCHS, MODEL_ID, REVISION, Tail, AutoModel, rows, scenarios,
)
from queue_candidates import frozen
from temporal_queue import CONFIG, labels, samples, validate_scores

import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score
import torch
from torch import nn
from torch.nn import functional as F

# 12 s crop gives STFT centers -5..5 s; the default DINO crop keeps 224/256.
OFF=(np.arange(16)+.5-8)*(8.75/16)


class DenseTail(Tail):
    def forward(self,z,n):
        for layer in self.tail:
            z=layer(z)
        z=self.final(z)[:,1:]
        assert z.shape[1]==256
        columns=z.reshape(len(z),16,16,384).mean(dim=1)
        n=n[:,None,:].expand(-1,16,-1)
        return self.head(torch.cat([columns,n],dim=-1))[...,0]


def train(model,bank,tr,y,fit_mask,mu,sd,device,seed,mode):
    arr=np.concatenate([np.column_stack([np.full(len(a),r),rows(bank[r],a),a]) for r,a in tr.items()])
    loc=np.floor(arr[:,2,None]+OFF).astype(int)
    truth=np.stack([y[r][ix] for r,ix in zip(arr[:,0],loc,strict=True)])
    allowed=np.stack([fit_mask[r][ix] for r,ix in zip(arr[:,0],loc,strict=True)])
    count=int(allowed.sum())
    pos=int(truth[allowed].sum())
    weight=torch.tensor((count-pos)/pos,device=device,dtype=torch.float32)
    trainable=[p for m in (model.tail,model.final) for p in m.parameters() if p.requires_grad]
    groups=[dict(params=model.head.parameters(),lr=.001)]
    if trainable:
        groups.append(dict(params=trainable,lr=.0003))
    optim=torch.optim.AdamW(groups,weight_decay=.01)
    rng=np.random.default_rng(seed)
    losses=[]
    for e in range(EPOCHS):
        model.train()
        shuf=rng.permutation(len(arr))
        values=[]
        for i in range(0,len(arr),BATCH):
            ix=shuf[i:i+BATCH]
            if not allowed[ix].any():
                continue
            z=torch.from_numpy(np.stack([bank[r][1][j] for r,j,_ in arr[ix]])).to(device,torch.float32)
            n=np.stack([bank[r][2][j] for r,j,_ in arr[ix]])
            n=torch.from_numpy((n-mu)/sd).to(device)
            ys=torch.from_numpy(truth[ix]).to(device,torch.float32)
            take=torch.from_numpy(allowed[ix]).to(device)
            loss=(F.binary_cross_entropy_with_logits(model(z,n),ys,pos_weight=weight,reduction="none")
                  *take).sum()/take.sum()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
            optim.step()
            values.append(float(loss.detach().cpu()))
        losses.append(float(np.mean(values)))
        print(mode,"epoch",e+1,round(losses[-1],5),flush=True)
    return dict(token_examples=count,token_positives=pos,loss=losses)


def predict(model,bank,anchors,mu,sd,device):
    model.eval()
    idx=rows(bank,anchors)
    out=[]
    with torch.inference_mode():
        for i in range(0,len(idx),BATCH):
            take=idx[i:i+BATCH]
            out.append(model(torch.from_numpy(bank[1][take]).to(device,torch.float32),
                       torch.from_numpy((bank[2][take]-mu)/sd).to(device)).sigmoid().cpu().numpy())
    return np.concatenate(out)


def delta(n,a,p):
    t=np.arange(n)
    j=np.searchsorted(a,t)
    left=np.maximum(j-1,0)
    right=np.minimum(j,len(a)-1)
    j=np.where(abs(a[right]-t)<abs(a[left]-t),right,left)
    d=t-a[j]
    taper=np.clip(1-abs(d)/5,0,1)
    mapped=np.stack([np.interp(np.arange(-4,5)+.5,OFF,row) for row in p])
    return taper*(2*mapped[j,np.clip(d+4,0,8)]-1)


def main():
    p=argparse.ArgumentParser()
    for key in ("data","psd","contrast","out"):
        p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device="mps" if torch.backends.mps.is_available() else "cpu"
    y=labels(args.data)
    detector=frozen(args.contrast,y)
    tr,ev,unique=scenarios(args,y,detector)
    paths=args.out/"cache"/"past"
    bank={}
    for r,a in unique.items():
        with np.load(paths/f"{r}_features.npz") as d:
            assert np.array_equal(d["anchors"],a)
            bank[r]=(a,np.load(paths/f"{r}_tokens.npy",mmap_mode="r"),d["values"])
    base=AutoModel.from_pretrained(MODEL_ID,revision=REVISION,local_files_only=True).eval().to(device)
    for mode in ("frozen","lora"):
        name=f"dino_dense_{mode}"
        scores,records={},{ }
        for f in CONFIG["folds"]:
            k=f["fold"]
            fit_mask,seed,_=samples(y,f)
            torch.manual_seed(seed)
            x=np.concatenate([bank[r][2][rows(bank[r],a)] for r,a in tr[k].items()])
            mu,sd=x.mean(0),np.maximum(x.std(0),.05)
            model=DenseTail(base,mode,x.shape[1]).to(device)
            started=perf_counter()
            print(name,"fold",k,flush=True)
            info=train(model,bank,tr[k],y,fit_mask,mu,sd,device,seed,mode)
            p={r:predict(model,bank[r],a,mu,sd,device) for r,a in ev[k].items()}
            d={r:delta(len(y[r]),ev[k][r],v) for r,v in p.items()}
            np.savez_compressed(args.out/"folds"/f"{name}_logits_{k}.npz",**{str(r):v for r,v in d.items()})
            scores[k]={r:expit(logit(np.clip(detector[k][r],1e-6,1-1e-6))+v) for r,v in d.items()}
            records[k]=dict(fold=f,seed=seed,elapsed_s=perf_counter()-started,**info)
        validate_scores(name,scores,y,args.out,dict(mode=mode,fit_label_subset="original V1 60k masks only",
             time_column_center_seconds=OFF.tolist(),epochs=EPOCHS,details=records,device=device))

if __name__=="__main__":
    main()
