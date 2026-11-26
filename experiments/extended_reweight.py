"""Difficulty-weight diagnostic: proxies consume labels beyond the final 60k.

Not a matched V1 label-budget ablation; see reports/research_recovery/PLAN.md.
"""
import argparse
import hashlib
from pathlib import Path
from time import perf_counter

from extended_grid import CONFIG, banks, build, dump, infer, uniform_arrays
from extended_replay import margins, references
from channel_fusion import robust_cut
from temporal_queue import labels, validate_scores

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import torch

POLICIES=("plain","neg","both","night","agreement","night_neg")
VIEWS=("contrast","spectral_stage")


def training_scores(args,f,data,y):
    k=f["fold"]
    cache=args.out/"search_proxies"
    cache.mkdir(exist_ok=True,parents=True)
    values={}
    records={}
    for r in f["fit"]:
        path=cache/f"proxy_{k}_{r}.npz"
        if path.exists():
            with np.load(path) as d:
                values[r]=d["score"]
                records[r]=str(d["sample_sha"])
            continue
        fit=[n for n in f["fit"] if n!=r]
        assert r not in fit and not set(fit)&set(f["calibration"]+f["validation"])
        seed=5100+100*k+r
        x,t,sha=uniform_arrays(data,y,fit,seed)
        model=HistGradientBoostingClassifier(learning_rate=.1,max_iter=100,max_leaf_nodes=15,
                min_samples_leaf=30,max_bins=63,l2_regularization=1,class_weight="balanced",
                early_stopping=False,random_state=seed)
        started=perf_counter()
        model.fit(x,t)
        values[r]=infer(model,data[r])
        records[r]=sha
        tmp=path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,score=values[r],sample_sha=sha)
        tmp.replace(path)
        print(f"proxy {k}/{r} {perf_counter()-started:.1f}s",flush=True)
    return values,records


def sampled(y,night_score,f):
    ns=f["fit"]
    offsets=np.r_[0,np.cumsum([len(y[r]) for r in ns])]
    seed=CONFIG["seed"]+f["fold"]
    picks=np.random.default_rng(seed).choice(offsets[-1],CONFIG["max_fit_seconds"],replace=False)
    p=np.empty(len(picks))
    nights=np.empty(len(picks),int)
    for r,a,b in zip(ns,offsets[:-1],offsets[1:],strict=True):
        ix=(picks>=a)&(picks<b)
        p[ix]=night_score[r][picks[ix]-a]
        nights[ix]=r
    return p,nights,hashlib.sha256(picks.tobytes()).hexdigest()


def weights(pol,t,n,p):
    units=np.zeros_like(p,dtype=float)
    for v in (0,1):
        rows=t==v
        if pol in ("night","night_neg"):
            groups=np.unique(n[rows])
            for r in groups:
                mask=rows&(n==r)
                units[mask]=len(t)/2/len(groups)/mask.sum()
        else:
            units[rows]=len(t)/2/rows.sum()
        if pol in ("neg","night_neg") and v==0:
            units[rows]*=1+2*p[rows]**2
        if pol=="both":
            units[rows]*=1+1.5*(p[rows]-v)**2
        if pol=="agreement":
            units[rows]*=1-.5*(p[rows]-v)**2
        units[rows]*=(len(t)/2)/units[rows].sum()
    assert np.isfinite(units).all() and units.min()>0
    assert np.isclose(units[t==0].sum(),len(t)/2) and np.isclose(units[t==1].sum(),len(t)/2)
    return units


def main():
    p=argparse.ArgumentParser()
    for key in ("data","psd","contrast","out","queue","channel"):
        p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(2)
    y=labels(args.data)
    ref=references(args,y)["queue"]
    b=banks(args)
    directory=args.out/"reweight"
    directory.mkdir(exist_ok=True,parents=True)
    all_scores={}
    for f in CONFIG["folds"]:
        k=f["fold"]
        proxy,hashes=training_scores(args,f,b["contrast"],y)
        p,n,sha=sampled(y,proxy,f)
        for view in VIEWS:
            x,t,confirm=uniform_arrays(b[view],y,f["fit"],CONFIG["seed"]+k)
            assert confirm==sha
            for pol in POLICIES:
                name=f"weighted_{view}_{pol}"
                path=directory/f"{name}_fold{k}.npz"
                report=directory/f"{name}_fold{k}.json"
                if path.exists() and report.exists():
                    with np.load(path) as d:
                        score={int(r):d[r] for r in d.files}
                else:
                    started=perf_counter()
                    w=weights(pol,t,n,p)
                    learner=build(("hgb",view,"large","full"),t,CONFIG["seed"]+k)
                    learner.set_params(class_weight=None,max_iter=220)
                    learner.fit(x,t,sample_weight=w)
                    score={r:infer(learner,b[view][r]) for r in f["calibration"]+f["validation"]}
                    tmp=path.with_suffix(".tmp.npz")
                    np.savez_compressed(tmp,**{str(r):s for r,s in score.items()})
                    tmp.replace(path)
                    dump(report,dict(fold=f,policy=pol,feature_view=view,fit_sample_sha256=sha,
                           set_rows=len(t),proxy_fit_sample_shas=hashes,settings=learner.get_params(),
                           weight_range=[float(w.min()),float(w.max())],elapsed_s=perf_counter()-started))
                    print(name,"fold",k,round(perf_counter()-started,1),flush=True)
                all_scores.setdefault(name,{})[k]=score
    for name,bank in all_scores.items():
        for suffix,x in (("",bank),("_blend",{k:{r:.8*ref[k][r]+.2*v for r,v in s.items()}
                                               for k,s in bank.items()})):
            m,cuts=margins(x,y,robust_cut)
            validate_scores(name+suffix,m,y,args.out,dict(
                 consistent_fit_sample=True,cross_fitted_training_nights=True,cutoffs=cuts),
                 fixed_cutoff=0)


if __name__=="__main__":
    main()
