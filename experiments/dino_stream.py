"""Causal proposal gate and older-frame-only DINO crop."""
import argparse
from collections import deque
import json
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter

from dino_adaptation import bank, run_one, paint
from queue_candidates import CHANNELS, MODEL_ID, REVISION, AutoImageProcessor, AutoModel, dsp_peaks, fit_anchors
from queue_fusion import probabilities
from temporal_queue import CONFIG, labels, samples, validate_scores

import numpy as np
from scipy.fft import rfft
from scipy.signal import get_window
import torch


def gate(score,cutoff):
    candidate=np.flatnonzero(score>=cutoff)
    chosen=[]
    old=7
    for a in candidate:
        if a>=old+4:
            chosen.append(a)
            old=a
    return np.array(chosen,dtype=int)


def forward_delta(n,a,p):
    t=np.arange(n)
    d=np.searchsorted(a,t,side="right")-1
    j=np.maximum(d,0)
    dist=t-a[j]
    taper=np.where(d>=0,np.clip(1-dist/4,0,1),0.)
    return taper*(2*p[j]-1), taper>0


def select_gate(y,score):
    candidates=np.unique(np.quantile(score,np.linspace(0,1,201)))
    results=[]
    for cut in candidates:
        a=gate(score,cut)
        if not len(a) or len(a)/len(y)>.06:
            continue
        _,mask=forward_delta(len(y),a,np.full(len(a),.5))
        coverage=float(y[mask].sum()/y.sum())
        results.append((coverage,-len(a),float(cut)))
    assert results
    return max(results)[2]


class SpectralBuffer:
    """One transform per overlapping 500-sample frame, reused by each crop."""
    def __init__(self):
        self.window=get_window("hann",500).astype(np.float32)
        self.samples=np.empty((3,0),dtype=np.float32)
        self.frames=deque(maxlen=51)

    def push(self,x):
        self.samples=np.column_stack((self.samples,x))
        while self.samples.shape[1]>=500:
            frame=self.samples[:,:500]
            z=rfft((frame-frame.mean(axis=1,keepdims=True))*self.window,workers=1)
            band=abs(z[:,2:70])**2*2/(250*(self.window**2).sum())
            self.frames.append(10*np.log10(np.maximum(band,1e-12)))
            self.samples=self.samples[:,50:]

    def crop(self):
        z=np.stack(self.frames,axis=-1)
        assert z.shape==(3,68,51)
        return z-z[...,:18].mean(axis=-1,keepdims=True)


def check_buffer(signal):
    buf=SpectralBuffer()
    recorded=[]
    for a in range(0,60):
        t=perf_counter()
        buf.push(signal[list(CHANNELS),a*250:(a+1)*250])
        if a>=11:
            x=buf.crop()
            recorded.append((perf_counter()-t)*1000)
            p,_=paint(signal,np.array([a]),"trailing")
            assert np.allclose(x,p[0],atol=5e-4,rtol=1e-5),(a,abs(x-p[0]).max())
    return dict(decisions=len(recorded),median_ms=float(np.median(recorded)),
                p95_ms=float(np.quantile(recorded,.95)))


def main():
    p=argparse.ArgumentParser()
    for key in ("data","psd","contrast","queue","out"):
        p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    args.device="mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    ys=labels(args.data)
    y=probabilities(SimpleNamespace(output=args.queue,data=args.data,contrast=args.contrast,
                                    psd=args.psd),ys,"causal")
    dsp={r:dsp_peaks(np.load(args.psd/f"psd_{r}.npy",mmap_mode="r")) for r in ys}
    tr,ev,unique={},{},{r:[] for r in ys}
    audit=[]
    for f in CONFIG["folds"]:
        k=f["fold"]
        masks,seed,_=samples(ys,f)
        tr[k]={r:a[a>=11] for r,a in fit_anchors(dsp,masks,seed).items()}
        c=f["calibration"][0]
        cut=select_gate(ys[c],y[k][c])
        ev[k]={r:gate(s,cut) for r,s in y[k].items()}
        for r,a in ev[k].items():
            assert len(a)
            _,support=forward_delta(len(ys[r]),a,np.full(len(a),.5))
            audit.append(dict(fold=k,record=r,calibration=r==c,trigger_cutoff=cut,calls=len(a),
                        seconds=len(ys[r]),positive=int(ys[r].sum()),
                        positive_in_support=int(ys[r][support].sum())))
        for r,a in (tr[k]|ev[k]).items():
            unique[r].append(a)
    candidates={r:np.unique(np.concatenate(a)) for r,a in unique.items()}
    s=np.load(args.data/"signal_0.npy",mmap_mode="r")
    timing=check_buffer(s)
    print("buffer equivalence",timing,flush=True)
    validate_scores("causal_detector_control",y,ys,args.out,dict(source="prior signal-only queue"))
    model=AutoModel.from_pretrained(MODEL_ID,revision=REVISION,local_files_only=True).eval().to(args.device)
    processor=AutoImageProcessor.from_pretrained(MODEL_ID,revision=REVISION,use_fast=False,local_files_only=True)
    data=bank(args,model,processor,candidates,"trailing")
    for mode in ("frozen","lora"):
        run_one(args,ys,model,"trailing",mode,data,tr,ev,y,delivery=forward_delta,lookahead=0)
    (args.out/"stream_metadata.json").write_text(json.dumps(dict(trigger_audit=audit,buffer_timing=timing,
                  crop="trailing twelve seconds, including completed second",budget=.06),indent=2)+"\n")


if __name__=="__main__":
    main()
