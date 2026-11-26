"""A small temporal U-Net for whole-recording Beacon classification."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from channel_montage import montage, frozen
from temporal_queue import (
    CONFIG, labels, make_chunks, samples, training_batch, training_loss, validate_scores,
)

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MARGIN=32
EPOCHS=12
WIDTH=48
BATCH=16
VARIANTS=("all","weighted","central_chin_eyes")


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv=nn.Conv1d(width,width,5,padding=2,groups=width)
        self.mix=nn.Conv1d(width,width,1)
        self.dropout=nn.Dropout(.1)

    def forward(self,x):
        return x+self.dropout(F.silu(self.mix(self.conv(x))))


class UNet(nn.Module):
    def __init__(self,features):
        super().__init__()
        self.project=nn.Conv1d(features,WIDTH,1)
        self.full=Residual(WIDTH)
        self.half_block=Residual(WIDTH)
        self.bottom=nn.Sequential(Residual(WIDTH),Residual(WIDTH))
        self.up_half=nn.Sequential(nn.Conv1d(2*WIDTH,WIDTH,1),Residual(WIDTH))
        self.up_full=nn.Sequential(nn.Conv1d(2*WIDTH,WIDTH,1),Residual(WIDTH))
        self.output=nn.Conv1d(WIDTH,3,1)

    def forward(self,x):
        x=x.transpose(1,2)
        t=x.shape[-1]
        x=F.pad(x,(0,(-t)%4))
        a=self.full(F.silu(self.project(x)))
        b=self.half_block(F.avg_pool1d(a,2))
        c=self.bottom(F.avg_pool1d(b,2))
        d=self.up_half(torch.cat([b,c.repeat_interleave(2,dim=-1)],dim=1))
        e=self.up_full(torch.cat([a,d.repeat_interleave(2,dim=-1)],dim=1))
        return self.output(e)[...,:t].transpose(1,2)


def gains(features):
    assert features==646
    w=np.ones(features,dtype=np.float32)
    for c in (0,1,10):
        for a,n in ((0,10),(126,10),(502,6),(574,6)):
            w[a+c*n:a+(c+1)*n] = 2
    for a in range(246,502,16):
        w[a+12:a+16]=2
    return w


def predict(net,x):
    device=next(net.parameters()).device
    buf=np.pad(x,((MARGIN,MARGIN),(0,0)))
    s=[]
    with torch.inference_mode():
        for a in range(0,len(x),4096):
            b=min(a+4096,len(x))
            p=net(torch.from_numpy(buf[a:b+2*MARGIN])[None].to(device))[0,MARGIN:MARGIN+b-a,0]
            s.append(p.sigmoid().cpu().numpy())
    return np.concatenate(s)


def fit(net,x,y,mask,seed):
    device=next(net.parameters()).device
    ids,target,allowed,trim=make_chunks(x,y,mask,MARGIN)
    # Provide right context explicitly. Fit loss stays on the original 60,000 points.
    idx=np.column_stack([ids,ids[:,-1:]+np.arange(1,MARGIN+1)])
    for i,(r,_) in enumerate(trim):
        idx[i]=idx[i].clip(0,len(y[r])-1)
    rng=np.random.default_rng(seed)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
    positive=target[...,0][allowed[...,0]].sum()
    boundary=(target[...,1:]*allowed[...,1,None]).sum((0,1))
    weights=torch.tensor([min(12,np.sqrt((60000-positive)/positive)),
                        *np.minimum(30,np.sqrt(allowed[...,1].sum()/np.maximum(boundary,1)))],
                        dtype=torch.float32,device=device)
    history=[]
    for e in range(EPOCHS):
        net.train()
        shuffled=rng.permutation(len(ids))
        losses=[]
        for a in range(0,len(ids),BATCH):
            batch=shuffled[a:a+BATCH]
            z=training_batch(x,idx,batch,trim)
            # Zero-padded global recording ends match whole-record inference.
            for j,i in enumerate(batch):
                r,_=trim[i]
                if ids[i,-1]==len(y[r])-1:
                    valid_from=np.flatnonzero(ids[i]==len(y[r])-1)[0]+1
                    z[j,valid_from:] = 0
            out=net(z.to(device))[:,MARGIN:-MARGIN]
            loss=training_loss(out,torch.tensor(target[batch],dtype=torch.float32,device=device),
                               torch.from_numpy(allowed[batch]).to(device),weights,True)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.detach().item())
        history.append(float(np.mean(losses)))
        if e in (0,5,EPOCHS-1):
            print("epoch",e+1,"loss",round(history[-1],5),flush=True)
    return history


def check(net,features):
    device=next(net.parameters()).device
    x=np.random.default_rng(7).normal(size=(4520,features)).astype(np.float32)
    full=np.pad(x,((MARGIN,MARGIN),(0,0)))
    with torch.inference_mode():
        expected=net(torch.from_numpy(full)[None].to(device))[0,MARGIN:-MARGIN,0].sigmoid().cpu().numpy()
    assert np.allclose(expected,predict(net,x),atol=6e-6,rtol=2e-5)


def main():
    cli=argparse.ArgumentParser()
    for name in ("data","contrast","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("variant",choices=VARIANTS)
    cli.add_argument("--device",choices=("cpu","mps"),default="cpu")
    args=cli.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    ys=labels(args.data)
    baseline=frozen(args.contrast,"contrast_blend",ys)
    x={r:montage(np.load(args.contrast/f"contrast_features_night{r}.npy",mmap_mode="r"),
                 "all" if args.variant=="weighted" else args.variant) for r in ys}
    scores,folds={},[]
    for f in CONFIG["folds"]:
        started=perf_counter()
        k=f["fold"]
        mask,seed,sha=samples(ys,f)
        torch.manual_seed(seed)
        rows=np.concatenate([x[r][m] for r,m in mask.items()])
        mean=rows.mean(0,dtype=np.float64)
        std=np.maximum(rows.std(0,dtype=np.float64),.05)
        bank={r:np.clip((v-mean)/std,-12,12).astype(np.float32) for r,v in x.items()}
        if args.variant=="weighted":
            for v in bank.values():
                v*=gains(v.shape[1])
        net=UNet(len(mean)).to(args.device)
        print("unet",args.variant,"fold",k,flush=True)
        history=fit(net,bank,ys,mask,seed)
        net.eval()
        check(net,len(mean))
        scores[k]={r:predict(net,bank[r]) for r in f["calibration"]+f["validation"]}
        for r,s in scores[k].items():
            np.savez_compressed(args.output/f"unet_{args.variant}_fold{k}_night{r}.npz",score=s)
        torch.save(dict(weights=net.state_dict(),mean=mean,std=std),args.output/f"unet_{args.variant}_fold{k}.pt")
        folds.append(dict(fold=k,seed=seed,fit_sample_hash=sha,fit_rows=60000,loss=history,
                          elapsed_s=perf_counter()-started))
    params=dict(model="UNet",variant=args.variant,feature_count=x[0].shape[1],threads=2,
                torch=torch.__version__,device=args.device,numpy=np.__version__,margin=MARGIN,width=WIDTH,epochs=EPOCHS,
                dropout=.1,AdamW=dict(lr=.002,weight_decay=.001),auxiliary_weight=.2,offline=True,
                fits=folds,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    name=f"unet_{args.variant}"
    validate_scores(name,scores,ys,args.output,params)
    blend={k:{r:.75*baseline[k][r]+.25*s for r,s in v.items()} for k,v in scores.items()}
    validate_scores(name+"_blend",blend,ys,args.output,dict(params,weights=[.75,.25]))


if __name__=="__main__":
    main()
