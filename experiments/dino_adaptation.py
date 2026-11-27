"""Train DINO heads and tail adapters on Beacon's autonomous proposals."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

from queue_candidates import (
    CHANNELS, MODEL_ID, REVISION, AutoImageProcessor, AutoModel, dsp_peaks,
    fit_anchors, frozen, images, spread, usable, vectorized_spectra,
)
from temporal_queue import CONFIG, labels, samples, validate_scores

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import stft, find_peaks
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch import nn
from torch.nn import functional as F

VIEWS=("raw","past","robust","smooth")
ADAPT={"raw":("frozen",),"past":("frozen","lora","full"),"robust":("frozen","lora"),
       "smooth":("frozen","lora")}
ABLATIONS=("numeric","vision")
BATCH=24
EPOCHS=6
RANK=4


def scenarios(args,y,base):
    dsp={r:dsp_peaks(np.load(args.psd/f"psd_{r}.npy",mmap_mode="r")) for r in y}
    tr,ev,unique={},{},{r:[] for r in y}
    for f in CONFIG["folds"]:
        k=f["fold"]
        m,seed,_=samples(y,f)
        tr[k]=fit_anchors(dsp,m,seed)
        ev[k]={}
        for r in f["calibration"]+f["validation"]:
            p=find_peaks(base[k][r],height=.15,distance=5)[0]
            ev[k][r]=np.union1d(dsp[r],p[usable(p,len(y[r]))])
        for r,a in (tr[k]|ev[k]).items():
            unique[r].append(a)
    return tr,ev,{r:np.unique(np.concatenate(v)) for r,v in unique.items()}


def db_spectrum(x):
    f,t,z=stft(x,fs=250,nperseg=500,noverlap=450,
               detrend="constant",scaling="psd",boundary=None,padded=False)
    band=(f>=1)&(f<35)
    return 10*np.log10(np.maximum(2*abs(z[:,:,band])**2,1e-12)), t


def paint(signal, anchors, view):
    if view=="trailing":
        return vectorized_spectra(signal,anchors-5)
    past,vector=vectorized_spectra(signal,anchors)
    if view=="past":
        return past,vector
    x=np.stack([signal[list(CHANNELS),(a-6)*250:(a+6)*250] for a in anchors])
    raw,_=db_spectrum(x)
    if view=="raw":
        return (raw+6)*.5,vector
    ext=[]
    for a in anchors:
        indices=np.arange((a-29)*250,(a-4)*250).clip(0,signal.shape[1]-1)
        ext.append(signal[np.array(CHANNELS)[:,None],indices])
    reference,_=db_spectrum(np.stack(ext))
    med=np.median(reference,axis=-1,keepdims=True)
    change=raw-med
    relative=np.where((anchors>=29)[:,None,None,None],change,past)
    if view=="smooth":
        relative=median_filter(relative,size=(1,1,3,3),mode="nearest")
    return relative,vector


def pref(model,x):
    z=model.embeddings(pixel_values=x)
    for layer in model.encoder.layer[:-2]:
        z=layer(z)
    return z


def bank(args,model,pre,anchors,view):
    root=args.out/"cache"/view
    root.mkdir(parents=True,exist_ok=True)
    records={}
    for r,a in anchors.items():
        token=root/f"{r}_tokens.npy"
        nums=root/f"{r}_features.npz"
        if not (token.exists() and nums.exists()):
            start=perf_counter()
            sig=np.load(args.data/f"signal_{r}.npy",mmap_mode="r")
            tmp=token.with_suffix(".tmp.npy")
            cache=None
            vectors=[]
            with torch.inference_mode():
                for i in range(0,len(a),24):
                    d,v=paint(sig,a[i:i+24],view)
                    rendered=pre(images=images(d),return_tensors="pt").pixel_values.to(args.device)
                    z=pref(model,rendered).cpu().numpy().astype(np.float16)
                    if cache is None:
                        cache=np.lib.format.open_memmap(tmp,mode="w+",dtype=np.float16,
                                                      shape=(len(a),*z.shape[1:]))
                    cache[i:i+len(z)]=z
                    vectors.append(v)
            cache.flush()
            del cache
            tmp.replace(token)
            np.savez_compressed(nums,anchors=a,values=np.concatenate(vectors))
            print("cached",view,r,len(a),round(perf_counter()-start,1),flush=True)
        with np.load(nums) as d:
            assert np.array_equal(d["anchors"],a)
            records[r]=(a,np.load(token,mmap_mode="r"),d["values"])
    return records


class Lora(nn.Module):
    def __init__(self,linear):
        super().__init__()
        self.base=linear.requires_grad_(False)
        self.left=nn.Linear(linear.in_features,RANK,bias=False)
        self.right=nn.Linear(RANK,linear.out_features,bias=False)
        nn.init.zeros_(self.right.weight)

    def forward(self,x):
        return self.base(x)+2*self.right(self.left(x))


class Tail(nn.Module):
    def __init__(self,model,mode,numeric):
        super().__init__()
        self.mode=mode
        self.tail=deepcopy(nn.ModuleList(list(model.encoder.layer[-2:]))).requires_grad_(mode=="full")
        self.final=deepcopy(model.layernorm).requires_grad_(mode=="full")
        if mode=="lora":
            for layer in self.tail:
                target=layer.attention.attention
                target.query=Lora(target.query)
                target.value=Lora(target.value)
        self.head=nn.Linear(384+numeric,1)

    def forward(self,z,n):
        if self.mode=="numeric":
            return F.linear(n,self.head.weight[:,384:],self.head.bias)[:,0]
        for layer in self.tail:
            z=layer(z)
        cls=self.final(z)[:,0,:]
        if self.mode=="vision":
            return F.linear(cls,self.head.weight[:,:384],self.head.bias)[:,0]
        return self.head(torch.cat((cls,n),dim=1))[:,0]


def rows(bank,anchors):
    i=np.searchsorted(bank[0],anchors)
    assert np.array_equal(bank[0][i],anchors)
    return i


def training(tail,bank,anchors,y,mean,std,device,seed,epochs):
    dataset=np.concatenate([np.column_stack((np.full(len(a),r),rows(bank[r],a),y[r][a]))
                            for r,a in anchors.items()]).astype(np.int64)
    rng=np.random.default_rng(seed)
    groups=[dict(params=tail.head.parameters(),lr=.001)]
    if tail.mode in ("lora","full"):
        rate=.0003 if tail.mode=="lora" else .00003
        weights=[p for m in (tail.tail,tail.final) for p in m.parameters() if p.requires_grad]
        assert weights
        groups.append(dict(params=weights,lr=rate))
    opt=torch.optim.AdamW(groups,weight_decay=.01)
    p=dataset[:,2].sum()
    weight=torch.tensor((len(dataset)-p)/p,dtype=torch.float32,device=device)
    result=[]
    for epoch in range(epochs):
        tail.train()
        order=rng.permutation(len(dataset))
        loss_data=[]
        for a in range(0,len(order),BATCH):
            sample=dataset[order[a:a+BATCH]]
            z=None
            if tail.mode!="numeric":
                z=torch.from_numpy(np.stack([bank[r][1][i] for r,i,_ in sample])).to(device,torch.float32)
            raw=np.stack([bank[r][2][i] for r,i,_ in sample])
            n=(raw-mean)/std
            pred=tail(z,torch.from_numpy(n).to(device,torch.float32))
            label=torch.from_numpy(sample[:,2].copy()).to(device,torch.float32)
            loss=F.binary_cross_entropy_with_logits(pred,label,pos_weight=weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tail.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            loss_data.append(float(loss.detach().cpu()))
        result.append(float(np.mean(loss_data)))
        print("epoch",epoch+1,"loss",round(result[-1],5),flush=True)
    return result,len(dataset),int(p)


def predict(tail,bank,a,mean,std,device):
    rows_i=rows(bank,a)
    result=[]
    tail.eval()
    with torch.inference_mode():
        for i in range(0,len(a),BATCH):
            take=rows_i[i:i+BATCH]
            z=None if tail.mode=="numeric" else torch.from_numpy(bank[1][take]).to(device,torch.float32)
            n=torch.from_numpy((bank[2][take]-mean)/std).to(device,torch.float32)
            result.append(tail(z,n).sigmoid().cpu().numpy())
    return np.concatenate(result).astype(np.float64)


def run_one(args,y,model,view,mode,data,tr,ev,base,*,delivery=spread,lookahead=6,epochs=EPOCHS):
    result,details={},[]
    out=args.out/"folds"
    out.mkdir(exist_ok=True)
    name=f"dino_{view}_{mode}"
    if epochs!=EPOCHS:
        name+=f"_e{epochs}"
    for f in CONFIG["folds"]:
        k=f["fold"]
        path=out/f"{name}_{k}.npz"
        metadata=path.with_suffix(".json")
        if path.exists() and metadata.exists():
            with np.load(path) as saved:
                result[k]={int(r):saved[r] for r in saved.files}
            details.append(json.loads(metadata.read_text()))
            continue
        seed=CONFIG["seed"]+k
        torch.manual_seed(seed)
        x=np.concatenate([data[r][2][rows(data[r],a)] for r,a in tr[k].items()])
        mu=x.mean(0)
        sd=np.maximum(x.std(0),.05)
        tail=Tail(model,mode,x.shape[1]).to(args.device)
        started=perf_counter()
        print(name,"fold",k,flush=True)
        losses,count,positive=training(tail,data,tr[k],y,mu,sd,args.device,seed,epochs)
        scores={r:predict(tail,data[r],a,mu,sd,args.device) for r,a in ev[k].items()}
        names=f["validation"]
        va=np.concatenate([y[r][ev[k][r]] for r in names])
        vp=np.concatenate([scores[r] for r in names])
        report=dict(fold=f,seed=seed,training_rows=count,training_positive=positive,
                    validation_anchor_AP=average_precision_score(va,vp),
                    validation_anchor_ROC=roc_auc_score(va,vp),losses=losses,
                    trainable_params=sum(p.numel() for p in tail.parameters() if p.requires_grad),
                    elapsed_s=perf_counter()-started)
        np.savez_compressed(path,**{str(r):s for r,s in scores.items()})
        metadata.write_text(json.dumps(report,indent=2)+"\n")
        torch.save(dict(model={k:v.cpu() for k,v in tail.state_dict().items()},mean=mu,std=sd),
                   out/f"{name}_{k}.pt")
        result[k]=scores
        details.append(report)
    logits={}
    for k,s in result.items():
        logits[k]={}
        for r,v in s.items():
            a=ev[k][r]
            delta,_=delivery(len(y[r]),a,v)
            logits[k][r]=delta
    mix={k:{r:expit(logit(np.clip(base[k][r],1e-6,1-1e-6))+v) for r,v in s.items()}
         for k,s in logits.items()}
    validate_scores(name,mix,y,args.out,dict(view=view,adapter=mode,weight=1,folds=details,
            model=None if mode=="numeric" else MODEL_ID,revision=None if mode=="numeric" else REVISION,
            epochs=epochs,device=args.device,
            torch=torch.__version__,lookahead_s=lookahead))
    for k,s in logits.items():
        np.savez_compressed(out/f"{name}_logits_{k}.npz",**{str(r):v for r,v in s.items()})


def main():
    cli=argparse.ArgumentParser()
    for key in ("data","contrast","psd","out"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--device",choices=("cpu","mps"),default="mps")
    cli.add_argument("--views",nargs="+",choices=VIEWS,default=("past","robust","raw"))
    variants=cli.add_mutually_exclusive_group()
    variants.add_argument("--ablations",action="store_true",help="Test numeric-only and vision-only on the recent-view candidates")
    variants.add_argument("--extended-lora",action="store_true",help="Train the earlier-median LoRA for twelve epochs")
    args=cli.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    y=labels(args.data)
    base=frozen(args.contrast,y)
    tr,ev,anchors=scenarios(args,y,base)
    args.out.mkdir(parents=True,exist_ok=True)
    model=AutoModel.from_pretrained(MODEL_ID,revision=REVISION,local_files_only=True).eval().to(args.device)
    pre=AutoImageProcessor.from_pretrained(MODEL_ID,revision=REVISION,use_fast=False,local_files_only=True)
    # Match the library forward path before caching.
    a=next(iter(anchors.values()))[:1]
    signal=np.load(args.data/"signal_0.npy",mmap_mode="r")
    p,_=paint(signal,a,"past")
    inputs=pre(images=images(p),return_tensors="pt").pixel_values.to(args.device)
    with torch.inference_mode():
        expected=model(pixel_values=inputs).last_hidden_state
        z=pref(model,inputs)
        for layer in model.encoder.layer[-2:]:
            z=layer(z)
        assert z.shape==expected.shape
        assert torch.allclose(model.layernorm(z),expected,atol=1e-5,rtol=2e-5)
    if args.extended_lora:
        arrays=bank(args,model,pre,anchors,"robust")
        run_one(args,y,model,"robust","lora",arrays,tr,ev,base,epochs=12)
        return
    for view in ("past",) if args.ablations else args.views:
        arrays=bank(args,model,pre,anchors,view)
        for mode in ABLATIONS if args.ablations else ADAPT[view]:
            run_one(args,y,model,view,mode,arrays,tr,ev,base)


if __name__=="__main__":
    main()
