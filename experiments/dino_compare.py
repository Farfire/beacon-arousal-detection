"""Evaluate DINO as a light addition to the strongest completed Beacon detector."""
import argparse
from pathlib import Path
from types import SimpleNamespace

from extended_decoding import decode, learn_cut, load as decoder
from extended_replay import references
from temporal_queue import CONFIG, labels, validate_scores

import numpy as np
from scipy.special import expit, logit
import torch


def compare(args,y,base,name):
    result={}
    rules=[]
    fn,sha=decoder(args.out)
    for f in CONFIG["folds"]:
        k=f["fold"]
        c=f["calibration"][0]
        bank=base[k]
        if name!="control":
            with np.load(args.out/"folds"/f"{name}_logits_{k}.npz") as d:
                bank={r:expit(logit(np.clip(s,1e-6,1-1e-6))+.35*d[str(r)]) for r,s in bank.items()}
        cut,cal=learn_cut(bank[c],y[c],.5,fn)
        threshold=logit(np.clip(cut,1e-6,1-1e-6))
        result[k]={r:decode(np.ascontiguousarray(logit(np.clip(s,1e-6,1-1e-6))),
                             threshold,.5,fn) for r,s in bank.items()}
        rules.append(dict(fold=k,cutoff=cut,calibration_f1=cal))
    return validate_scores(f"strong_{name}",result,y,args.out,dict(
            method=name,base="frozen queue+U-Net, .5 logit hysteresis",
            adapter_delta_weight=0 if name=="control" else .35,
            calibration=rules,decoder_sha256=sha),fixed_cutoff=.5)


def main():
    p=argparse.ArgumentParser()
    for key in ("data","psd","contrast","queue","channel","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("names",nargs="*")
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    y=labels(args.data)
    base=references(args,y)["queue_unet"]
    control=compare(args,y,base,"control")
    assert abs(control["pooled"]["f1"]-.7925362460178141)<1e-12
    for name in args.names:
        compare(args,y,base,name)


if __name__=="__main__":
    main()
