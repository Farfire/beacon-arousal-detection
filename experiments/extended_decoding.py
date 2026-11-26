"""Compare fixed hysteresis and interval decoders against model thresholds."""
import argparse
import ctypes as ct
import hashlib
from pathlib import Path
from subprocess import run
from time import perf_counter

from extended_grid import CONFIG, dump
from extended_replay import references
from temporal_queue import intervals, labels, validate_scores

import numpy as np
from scipy.special import logit
import torch

POLICIES=(("hyst05",.5),("hyst10",1.),("span2_24",(2,24,1.)),
          ("span3_24",(3,24,1.)),("span2_36",(2,36,2.)),("span3_36",(3,36,3.)))


def load(out):
    source=Path(__file__).with_suffix(".c").with_name("extended_intervals.c")
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    binary=out/f"intervals_{digest[:12]}.dylib"
    if not binary.exists():
        run(["clang","-O3","-Wall","-Wextra","-dynamiclib",str(source),"-o",str(binary)],check=True)
    library=ct.CDLL(str(binary))
    fn=library.best_intervals
    fn.argtypes=[np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags="C_CONTIGUOUS"),
                 ct.c_int,ct.c_int,ct.c_int,ct.c_double,ct.c_double,
                 np.ctypeslib.ndpointer(dtype=np.int8,ndim=1,flags="C_CONTIGUOUS")]
    fn.restype=ct.c_int
    return fn,digest


def decode(s,cut,params,fn):
    if isinstance(params,float):
        low=intervals(s>=cut-params)
        cumsum=np.r_[0,np.cumsum(s>=cut)]
        keep=low[cumsum[low[:,1]]>cumsum[low[:,0]]]
        d=np.zeros(len(s)+1,dtype=np.int16)
        d[keep[:,0]]=1
        d[keep[:,1]]=-1
        return np.cumsum(d[:-1])>0
    low,high,cost=params
    data=np.empty(len(s),dtype=np.int8)
    if fn(s,len(s),low,high,float(cut),cost,data):
        raise MemoryError("interval decoder cannot allocate")
    return data.astype(bool,copy=False)


def check(fn):
    rng=np.random.default_rng(42)
    for n in range(3,10):
        for _ in range(6):
            x=rng.normal(size=n)
            for lo,hi,cost in ((2,4,.6),(3,6,.2)):
                candidate=decode(x,0.,(lo,hi,cost),fn)
                best=0.
                for num in range(2**n):
                    flag=bool_masks(num,n)
                    regions=intervals(flag)
                    if len(regions)==0 or np.all((np.diff(regions,axis=1)>=lo)&(
                                                   np.diff(regions,axis=1)<=hi)):
                        best=max(best,x[flag].sum()-cost*len(regions))
                assert np.isclose(x[candidate].sum()-cost*len(intervals(candidate)),best)
    s=np.array([0,.7,.9,.65,-1,.6,.1])
    assert np.array_equal(decode(s,.8,.2,fn),[False,True,True,True,False,False,False])


def bool_masks(x,n):
    return (x & (1 << np.arange(n)))!=0


def learn_cut(proba,y,params,fn):
    grid=np.unique(np.quantile(proba,np.linspace(0,1,201)))
    logits=np.ascontiguousarray(logit(np.clip(proba,1e-6,1-1e-6)))
    values=[]
    y=y.astype(bool)
    for cut in logit(np.clip(grid,1e-6,1-1e-6)):
        pred=decode(logits,cut,params,fn)
        den=y.sum()+pred.sum()
        values.append(2*(y&pred).sum()/den if den else 0.)
    index=int(np.argmax(values))
    return float(grid[index]),float(values[index])


def apply(args,y,bankname,bank,fn,digest):
    result={}
    for name,params in POLICIES:
        started=perf_counter()
        scores={}
        detail=[]
        for fold in CONFIG["folds"]:
            k=fold["fold"]
            c=fold["calibration"][0]
            t,cal=learn_cut(bank[k][c],y[c],params,fn)
            tlogit=logit(np.clip(t,1e-6,1-1e-6))
            scores[k]={r:decode(np.ascontiguousarray(logit(np.clip(s,1e-6,1-1e-6))),tlogit,params,fn)
                           for r,s in bank[k].items()}
            detail.append(dict(fold=k,calibration=c,emission_threshold=t,calibration_f1=cal))
        label=f"decode_{bankname}_{name}"
        v=validate_scores(label,scores,y,args.out,dict(source=bankname,policy=name,settings=params,
                    selection="standard 201 calibration quantiles and fixed structure",score="binary decision",
                    rules=detail,duration_limits=not isinstance(params,float),
                    elapsed_s=perf_counter()-started,decoder_sha256=digest,offline=True),
                    fixed_cutoff=.5)
        result[label]=v["pooled"]
    dump(args.out/f"decoders_{bankname}.json",result)


def main():
    p=argparse.ArgumentParser()
    for key in ("data","psd","contrast","out","queue","channel"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--nested-only",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(2)
    y=labels(args.data)
    fn,digest=load(args.out)
    check(fn)
    if args.nested_only:
        banks={"nested_family":{}}
        for k in range(3):
            with np.load(args.out/"final"/f"family_average_fold{k}.npz") as data:
                banks["nested_family"][k]={int(r):data[r] for r in data.files}
    else:
        banks=references(args,y)
    for name,b in banks.items():
        apply(args,y,name,b,fn,digest)


if __name__=="__main__":
    main()
