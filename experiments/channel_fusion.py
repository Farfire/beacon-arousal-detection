"""Fixed score transformations and calibration choices for the Beacon shortlist."""
import argparse
from pathlib import Path
from types import SimpleNamespace

from channel_montage import frozen
from queue_fusion import probabilities
from temporal_queue import CONFIG, labels, validate_scores

import numpy as np
from scipy.special import expit, logit
from scipy.stats import rankdata
import torch

SEEDS=("offline_rich","offline_rich_seed1000","offline_rich_seed2000")


def score_above(y,s,thresholds):
    order=np.argsort(s)
    idx=np.searchsorted(s[order],thresholds,side="left")
    prefix=np.r_[0,np.cumsum(y[order])]
    den=y.sum()+len(y)-idx
    return np.divide(2*(prefix[-1]-prefix[idx]),den,out=np.zeros(len(den)),where=den!=0)


def robust_cut(y,s):
    grid=np.unique(np.quantile(s,np.linspace(0,1,201)))
    split=np.array_split(np.arange(len(y)),3)
    f=score_above(y,s,grid)
    component=np.mean([score_above(y[i],s[i],grid) for i in split],axis=0)
    return float(grid[np.argmax((f+component)*.5)])


def merge(p,q,method):
    if method=="arithmetic":
        return .75*p+.25*q
    if method=="rank":
        return (.75*rankdata(p,method="average")+.25*rankdata(q,method="average"))/len(p)
    p,q=np.clip(p,1e-6,1-1e-6),np.clip(q,1e-6,1-1e-6)
    if method=="odds":
        return expit(.75*logit(p)+.25*logit(q))
    return np.exp(.75*np.log(p)+.25*np.log(q))


def main():
    p=argparse.ArgumentParser()
    for name in ("data","contrast","psd","queue","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--finalists",nargs="*",default=[])
    p.add_argument("--finalists-only",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    ys=labels(args.data)
    base=frozen(args.contrast,"contrast_blend",ys)
    models=[probabilities(SimpleNamespace(output=args.queue,data=args.data,contrast=args.contrast,
                                          psd=args.psd),ys,n) for n in SEEDS]
    average={k:{r:np.mean([m[k][r] for m in models],axis=0) for r in nights} for k,nights in base.items()}
    reference={}
    for method in ("arithmetic","odds","geometric","rank"):
        x={k:{r:merge(p,average[k][r],method) for r,p in v.items()} for k,v in base.items()}
        if method=="arithmetic":
            reference=x
        if args.finalists_only:
            continue
        info=dict(method=method,queue_weight=.25,offline=True,pretrained=False)
        result=validate_scores(f"queue_fusion_{method}",x,ys,args.output,info)
        if method=="arithmetic":
            assert abs(result["pooled"]["f1"]-.776324940881903)<1e-12
        if method in ("arithmetic","odds"):
            cutoffs={}
            for f in CONFIG["folds"]:
                k=f["fold"];r=f["calibration"][0]
                cutoffs[k]=robust_cut(ys[r],x[k][r])
            centered={k:{r:v-cutoffs[k] for r,v in nights.items()} for k,nights in x.items()}
            validate_scores(f"queue_fusion_{method}_robust_cut",centered,ys,args.output,
                  dict(info,calibration_cutoffs=cutoffs,cutoff_objective="50% pooled + 50% thirds mean"),
                  fixed_cutoff=0)
    for name in args.finalists:
        by_fold={}
        for k,nights in reference.items():
            by_fold[k]={}
            for r,base_score in nights.items():
                with np.load(args.output/f"{name}_fold{k}_night{r}.npz") as d:
                    by_fold[k][r]=.9*base_score+.1*d["score"]
        params=dict(candidate=name,weight=.1,base="prior three-seed 25% arithmetic blend")
        validate_scores(f"queue_plus_{name}",by_fold,ys,args.output,params)
        thresholds={f["fold"]:robust_cut(ys[f["calibration"][0]],
                    by_fold[f["fold"]][f["calibration"][0]]) for f in CONFIG["folds"]}
        margin={k:{r:x-thresholds[k] for r,x in v.items()} for k,v in by_fold.items()}
        validate_scores(f"queue_plus_{name}_robust_cut",margin,ys,args.output,
               dict(params,calibration_cutoffs=thresholds,
                    cutoff_objective="50% pooled + 50% thirds mean"),fixed_cutoff=0.)


if __name__=="__main__":
    main()
