"""Evaluate DINO as a light addition to the strongest completed Beacon detector."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

from extended_decoding import decode, learn_cut, load as decoder
from extended_replay import references
from temporal_queue import CONFIG, intervals, labels, validate_scores

import numpy as np
from scipy.special import expit, logit
import torch

EDGE_WIDTHS=((.5,.5),(0.,.5),(.5,0.),(.3,.8),(.8,.3))
ENSEMBLES={
    "dino_ensemble_numeric": ("dino_robust_lora", "dino_past_numeric"),
    "dino_ensemble_smooth": ("dino_robust_lora", "dino_smooth_frozen"),
}


def edges(scores,cut,entry,exit):
    high=intervals(scores>=cut)
    left=intervals(scores>=cut-entry)
    right=intervals(scores>=cut-exit)
    start=left[np.searchsorted(left[:,1],high[:,0],side="right"),0]
    stop=right[np.searchsorted(right[:,0],high[:,1]-1,side="right")-1,1]
    diff=np.zeros(len(scores)+1,dtype=np.int32)
    np.add.at(diff,start,1)
    np.add.at(diff,stop,-1)
    return np.cumsum(diff[:-1])>0


def compare_edges(args,y,base):
    result={}
    rules=[]
    fn,_=decoder(args.out)
    for f in CONFIG["folds"]:
        k=f["fold"]
        c=f["calibration"][0]
        with np.load(args.out/"folds"/f"dino_past_numeric_logits_{k}.npz") as d:
            bank={r:logit(np.clip(s,1e-6,1-1e-6))+.35*d[str(r)] for r,s in base[k].items()}
        cal=bank[c]
        truth=y[c].astype(bool)
        cuts=logit(np.clip(np.unique(np.quantile(expit(cal),np.linspace(0,1,201))),1e-6,1-1e-6))
        trials=[]
        for entry,exit in EDGE_WIDTHS:
            ranking=[]
            for cut in cuts:
                p=edges(cal,cut,entry,exit)
                ranking.append(2*(truth&p).sum()/(truth.sum()+p.sum()))
            best=int(np.argmax(ranking))
            trials.append(dict(calibration_f1=ranking[best],cutoff_logit=float(cuts[best]),entry=entry,exit=exit))
        ref=trials[0]["cutoff_logit"]
        assert np.array_equal(edges(cal,ref,.5,.5),decode(np.ascontiguousarray(cal),ref,.5,fn))
        chosen=max(trials,key=lambda row:row["calibration_f1"])
        result[k]={r:edges(s,chosen["cutoff_logit"],chosen["entry"],chosen["exit"]) for r,s in bank.items()}
        rules.append(dict(fold=k,selected=chosen,trials=trials))
    return validate_scores("strong_dino_numeric_asymmetric",result,y,args.out,dict(
        base="spectral bands only plus temporal reference",calibration=rules,adapter_delta_weight=.35),
        fixed_cutoff=.5)


def compare(args,y,base,name):
    result={}
    rules=[]
    fn,sha=decoder(args.out)
    for f in CONFIG["folds"]:
        k=f["fold"]
        c=f["calibration"][0]
        bank=base[k]
        if name!="control":
            members=ENSEMBLES.get(name,(name,))
            with ExitStack() as stack:
                outputs=[stack.enter_context(np.load(args.out/"folds"/f"{m}_logits_{k}.npz")) for m in members]
                bank={r:expit(logit(np.clip(s,1e-6,1-1e-6))+.35*np.mean([d[str(r)] for d in outputs],axis=0))
                      for r,s in bank.items()}
        cut,cal=learn_cut(bank[c],y[c],.5,fn)
        threshold=logit(np.clip(cut,1e-6,1-1e-6))
        result[k]={r:decode(np.ascontiguousarray(logit(np.clip(s,1e-6,1-1e-6))),
                             threshold,.5,fn) for r,s in bank.items()}
        rules.append(dict(fold=k,cutoff=cut,calibration_f1=cal))
    return validate_scores(f"strong_{name}",result,y,args.out,dict(
            method=name,base="frozen queue+U-Net, .5 logit hysteresis",
            adapter_delta_weight=0 if name=="control" else .35,
            ensemble_members=ENSEMBLES.get(name),
            calibration=rules,decoder_sha256=sha),fixed_cutoff=.5)


def main():
    p=argparse.ArgumentParser()
    for key in ("data","psd","contrast","queue","channel","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("names",nargs="*")
    p.add_argument("--edge-check",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    y=labels(args.data)
    base=references(args,y)["queue_unet"]
    control=compare(args,y,base,"control")
    assert abs(control["pooled"]["f1"]-.7925362460178141)<1e-12
    for name in args.names:
        compare(args,y,base,name)
    if args.edge_check:
        compare_edges(args,y,base)


if __name__=="__main__":
    main()
