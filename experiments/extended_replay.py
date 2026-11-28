"""Frozen reference replay, calibration transfer diagnostic, and matched ensembles."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from extended_grid import CONFIG, FAMILIES, dump
from channel_fusion import robust_cut
from queue_fusion import probabilities
from temporal_queue import frozen, labels, validate_scores

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from temporal_queue import calibrate


def references(args,y):
    base=frozen(args.contrast,y)
    replay=SimpleNamespace(output=args.queue,contrast=args.contrast,data=args.data,psd=args.psd)
    fits=[probabilities(replay,y,name) for name in ("offline_rich","offline_rich_seed1000","offline_rich_seed2000")]
    queue={k:{r:.75*s+.25*np.mean([model[k][r] for model in fits],axis=0)
                  for r,s in nights.items()} for k,nights in base.items()}
    unet={}
    for k,nights in queue.items():
        unet[k]={}
        for r,s in nights.items():
            with np.load(args.channel/f"unet_all_fold{k}_night{r}.npz") as d:
                unet[k][r]=.9*s+.1*d["score"]
    return {"contrast":base,"queue":queue,"queue_unet":unet}


def margins(score,y,method):
    cuts={}
    for f in CONFIG["folds"]:
        k=f["fold"];r=f["calibration"][0]
        cuts[k]=method(y[r],score[k][r])
    return {k:{r:s-cuts[k] for r,s in night.items()} for k,night in score.items()},cuts


def confusion(y,s,cut):
    mask=s>=cut
    return dict(f1=f1_score(y,mask,zero_division=0),precision=precision_score(y,mask,zero_division=0),
                recall=recall_score(y,mask,zero_division=0),predicted=int(mask.sum()),positive=int(y.sum()))


def stress(args,banks,y):
    results={}
    for name,bank in banks.items():
        for Cut,rule in ((calibrate,"plain"),(robust_cut,"thirds")):
            rotated, official, selected=[],[],[]
            for f in CONFIG["folds"]:
                k=f["fold"];cal=f["calibration"][0]
                hold=sorted(f["calibration"]+f["validation"])
                cut={r:Cut(y[r],bank[k][r]) for r in hold}
                for r in f["validation"]:
                    row=confusion(y[r],bank[k][r],cut[cal])
                    official.append(dict(fold=k,test=r,calibration=cal,cutoff=float(cut[cal]),**row))
                    for c in hold:
                        if c not in (r,cal):
                            row=confusion(y[r],bank[k][r],cut[c])
                            rotated.append(dict(fold=k,test=r,calibration=c,cutoff=float(cut[c]),**row))
                    all_scores=[x["f1"] for x in official+rotated if x["test"]==r]
                    selected.append(dict(record=r,min_f1=min(all_scores),max_f1=max(all_scores),
                                         range=max(all_scores)-min(all_scores)))
            results[f"{name}_{rule}"]=dict(official=official,rotated=rotated,per_night_range=selected,
                      median_range=float(np.median([t["range"] for t in selected])),
                      worst_range=float(max(t["range"] for t in selected)))
    dump(args.out/"calibration_transfer.json",dict(protocol="frozen fold-local held-out-night diagnostic",
        label_role="each rotated calibration recording is excluded from that pair's test and original fit",
        diagnostic_only=True,results=results))
    margin,cuts=margins(banks["queue"],y,robust_cut)
    ref=validate_scores("reference_queue_thirds",margin,y,args.out,dict(thresholds=cuts,frozen=True),fixed_cutoff=0)
    assert abs(ref["pooled"]["f1"]-.7840553235908142)<1e-12
    for name,result in results.items():
        print(name,len(result["rotated"]),round(result["median_range"],3),round(result["worst_range"],3),flush=True)


def evaluate_grid(args,banks,y):
    final=args.out/"final"
    family={f:{} for f in FAMILIES}
    overall={}
    selected={}
    for k in range(3):
        selected[k]=json.loads((final/f"selection_fold{k}.json").read_text())
        for f in FAMILIES:
            with np.load(final/f"{f}_fold{k}.npz") as d:
                family[f][k]={int(r):d[r] for r in d.files}
        overall[k]=family[selected[k]["winner"][0]][k]
    average={k:{r:np.mean([m[k][r] for m in family.values()],axis=0)
                     for r in s} for k,s in overall.items()}
    combo={k:{r:.75*banks["queue"][k][r]+.25*s for r,s in v.items()} for k,v in average.items()}
    meta=dict(policy="inner-night AP, frozen outer calibration; fixed family fusion weights",
              selection=selected,protocol=CONFIG)
    for name,score in {**family,"nested_overall":overall,"nested_family_average":average,
                       "nested_queue_25pct":combo}.items():
        validate_scores(name,score,y,args.out,meta)
        adjusted,cuts=margins(score,y,robust_cut)
        validate_scores(name+"_thirds",adjusted,y,args.out,dict(meta,thresholds=cuts),fixed_cutoff=0)
    for k,s in average.items():
        dump(final/f"family_average_fold{k}.json",dict(calibration=CONFIG["folds"][k]["calibration"]))
        np.savez_compressed(final/f"family_average_fold{k}.npz",**{str(r):v for r,v in s.items()})
    dump(args.out/"nested_summary.json",dict(search_source_sha256=hashlib.sha256(
             Path(__file__).with_name("extended_grid.py").read_bytes()).hexdigest(),**meta))


def main():
    p=argparse.ArgumentParser()
    for name in ("data","psd","contrast","out","queue","channel"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("task",choices=("stress","grid"))
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    y=labels(args.data)
    b=references(args,y)
    if args.task=="stress":
        stress(args,b,y)
    else:
        evaluate_grid(args,b,y)


if __name__=="__main__":
    main()
