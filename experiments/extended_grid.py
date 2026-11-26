"""Resumable, night-nested model selection on the frozen Beacon outer protocol."""
import argparse
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import platform
from time import perf_counter
import traceback
import warnings

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS"):
    os.environ[key]="2"

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
import sklearn

from temporal_queue import CONFIG, calibrate, labels, samples
from channel_fusion import score_above
from channel_montage import robust

FAMILIES=("hgb","cat","lgb","xgb")
VIEWS=("contrast","spectral_stage")
BANDS=((1,4),(4,8),(8,12),(12,16),(16,25),(25,35))
GRID=list(product(FAMILIES,VIEWS,("small","large"),("sqrt","full")))


def spec_name(spec):
    return "__".join(spec)


def dump(path,obj):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,indent=2)+"\n")
    temp.replace(path)


def extras(psd,stage):
    bands=np.stack([psd[...,l:h].sum(axis=-1) for l,h in BANDS],axis=-1)
    n=len(bands)
    db=10*np.log10(np.maximum(bands,1e-12))
    view=db.reshape(n,-1)
    lvl=np.empty_like(view)
    for s in np.unique(stage):
        keep=stage==s
        ref=view[keep] if keep.sum()>=60 else view
        lvl[keep]=view[keep]-np.median(ref,axis=0)
    blocks=[robust(view),lvl,np.tanh(lvl/6)]
    for width in (4,12):
        smoothed=uniform_filter1d(bands,width,axis=0,mode="nearest")
        level=10*np.log10(np.maximum(smoothed,1e-12))
        blocks.append(robust(level.reshape(n,-1)))
        blocks.append((db-level).reshape(n,-1))
    beta_delta=db[...,4:].mean(axis=2)-db[...,0]
    theta_alpha=db[...,1]-db[...,2]
    blocks.extend([robust(beta_delta),robust(theta_alpha)])
    ages=np.arange(n)-np.maximum.accumulate(np.where(np.r_[True,stage[1:]!=stage[:-1]],np.arange(n),0))
    reverse=stage[::-1]
    ends=(np.arange(n)-np.maximum.accumulate(np.where(np.r_[True,reverse[1:]!=reverse[:-1]],
                                                           np.arange(n),0)))[::-1]
    blocks.extend([np.log1p(ages)[:,None],np.log1p(ends)[:,None]])
    value=np.column_stack(blocks).astype(np.float32)
    assert len(value)==n and np.isfinite(value).all()
    return value


def prepare(args):
    y=labels(args.data)
    hyp=pd.read_csv(args.data/"hypnograms.csv")
    cache=args.out/"cache"
    cache.mkdir(exist_ok=True,parents=True)
    for r,t in y.items():
        path=cache/f"spectral_stage_{r}.npy"
        if path.exists():
            continue
        h=hyp[hyp.record==r]
        stage=h.stage.to_numpy()[np.searchsorted(h.start_s,np.arange(len(t)),side="right")-1]
        p=np.load(args.psd/f"psd_{r}.npy",mmap_mode="r")
        base=np.load(args.contrast/f"contrast_features_night{r}.npy",mmap_mode="r")
        assert p.shape[:2]==(len(t),12) and base.shape==(len(t),646)
        x=np.column_stack([base,extras(p[...,:36],stage)])
        tmp=path.with_suffix(".tmp.npy")
        np.save(tmp,x)
        tmp.replace(path)
        print("stage spectrum",r,x.shape,flush=True)


def banks(args):
    return {
      "contrast":{r:np.load(args.contrast/f"contrast_features_night{r}.npy",mmap_mode="r") for r in range(10)},
      "spectral_stage":{r:np.load(args.out/"cache"/f"spectral_stage_{r}.npy",mmap_mode="r") for r in range(10)}
    }


def inner_splits(f):
    outer=sorted(f["fit"])
    audit=[outer[0],outer[len(outer)//2],outer[-1]]
    out=[]
    for k,v in enumerate(audit):
        c=audit[(k+1)%len(audit)]
        fit=[r for r in outer if r not in (v,c)]
        assert set(fit)|{c,v}==set(outer) and not (set(fit)&{c,v})
        assert not (set(outer)&set(f["calibration"]+f["validation"]))
        out.append(dict(fit=fit,calibration=[c],validation=[v],seed=4200+10*f["fold"]+k))
    return out


def uniform_arrays(bank,y,fit,seed):
    offsets=np.r_[0,np.cumsum([len(y[r]) for r in fit])]
    row=np.random.default_rng(seed).choice(offsets[-1],min(CONFIG["max_fit_seconds"],offsets[-1]),replace=False)
    x=np.empty((len(row),bank[fit[0]].shape[1]),dtype=np.float32)
    target=np.empty(len(row),dtype=np.int8)
    for r,a,b in zip(fit,offsets[:-1],offsets[1:],strict=True):
        mask=(row>=a)&(row<b)
        idx=row[mask]-a
        x[mask]=bank[r][idx]
        target[mask]=y[r][idx]
    return x,target,hashlib.sha256(row.tobytes()).hexdigest()


def build(spec,y,seed):
    family,_,capacity,w=spec
    big=capacity=="large"
    ratio=(len(y)-y.sum())/y.sum()
    weight=float(np.sqrt(ratio) if w=="sqrt" else ratio)
    if family=="hgb":
        return HistGradientBoostingClassifier(random_state=seed,max_iter=300 if big else 160,
                  learning_rate=.05 if big else .08,max_leaf_nodes=31 if big else 15,
                  min_samples_leaf=35,l2_regularization=3,max_bins=127,
                  early_stopping=False,class_weight={0:1,1:weight})
    if family=="cat":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=700 if big else 450,depth=8 if big else 5,
                  learning_rate=.04 if big else .065,class_weights=[1.,weight],l2_leaf_reg=5,
                  thread_count=2,random_seed=seed,task_type="CPU",verbose=False,allow_writing_files=False)
    if family=="lgb":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=650 if big else 370, num_leaves=47 if big else 19,
                  learning_rate=.035 if big else .065,colsample_bytree=.8,min_child_samples=40,
                  reg_lambda=4,scale_pos_weight=weight,n_jobs=2,random_state=seed,
                  deterministic=True,force_col_wise=True,verbosity=-1)
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=600 if big else 340, max_depth=7 if big else 4,
               learning_rate=.035 if big else .065,colsample_bytree=.8,min_child_weight=8,
               reg_lambda=4,scale_pos_weight=weight,n_jobs=2,random_state=seed,
               tree_method="hist",max_bin=127,verbosity=0)


def infer(model,x):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="X does not have valid feature names")
        score=model.predict_proba(x)[:,1]
    score=uniform_filter1d(score.astype(np.float64),5,mode="nearest")
    assert np.isfinite(score).all()
    return score


def fit_once(spec,bank,y,split,seed):
    t=perf_counter()
    x,target,sha=uniform_arrays(bank,y,split["fit"],seed)
    assert target.sum()>0
    model=build(spec,target,seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(x,target)
    score={r:infer(model,bank[r]) for r in split["calibration"]+split["validation"]}
    result=dict(fit_sample_seconds=len(target),fit_positive_seconds=int(target.sum()),sample_sha=sha,
                seed=seed,settings=model.get_params(),elapsed_s=perf_counter()-t,
                warnings=[str(w.message) for w in caught],
                versions=dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,
                              estimator_package=__import__(type(model).__module__.split(".")[0]).__version__),
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return score,result


def per_inner(args,f,b,y):
    directory=args.out/"grid"/f"fold{f['fold']}"
    directory.mkdir(exist_ok=True,parents=True)
    specs=[spec for spec in GRID if spec[0] in args.families]
    for spec in specs:
        path=directory/(spec_name(spec)+".json")
        if path.exists():
            continue
        started=perf_counter()
        record=dict(spec=spec,status="running",fold=f["fold"],inner=[])
        try:
            for inner_index,split in enumerate(inner_splits(f)):
                score,m=fit_once(spec,b[spec[1]],y,split,split["seed"])
                c=split["calibration"][0]
                v=split["validation"][0]
                np.savez_compressed(directory/f"{spec_name(spec)}_inner{inner_index}.npz",
                                    **{str(r):s for r,s in score.items()})
                cutoff=calibrate(y[c],score[c])
                ap=float(average_precision_score(y[v],score[v]))
                held=float(score_above(y[v],score[v],np.array([cutoff]))[0])
                record["inner"].append(dict(split=split,average_precision=ap,
                                    transferred_f1=held,cutoff=cutoff,**m))
            record.update(status="complete",inner_mean_ap=float(np.mean(
                [x["average_precision"] for x in record["inner"]])),
                inner_mean_transferred_f1=float(np.mean([x["transferred_f1"] for x in record["inner"]])))
        except Exception:
            record.update(status="failed",error=traceback.format_exc())
        record["elapsed_s"]=perf_counter()-started
        dump(path,record)
        print("nested",f["fold"],spec_name(spec),record["status"],
              record.get("inner_mean_ap"),round(record["elapsed_s"],1),flush=True)


def per_final(args,f,b,y):
    k=f["fold"]
    directory=args.out/"grid"/f"fold{k}"
    rows=[json.loads(x.read_text()) for x in directory.glob("*__*.json")]
    assert len(rows)==len(GRID) and all(x["status"]=="complete" for x in rows)
    selected={}
    queue=[]
    for family in FAMILIES:
        rank=sorted([d for d in rows if d["spec"][0]==family],
                    key=lambda d:(-d["inner_mean_ap"],-d["inner_mean_transferred_f1"],spec_name(d["spec"])))
        selected[family]=rank[0]
        queue.append(rank[0])
    args.out.joinpath("final").mkdir(exist_ok=True)
    selected["overall"]=sorted(queue,key=lambda d:(-d["inner_mean_ap"],-d["inner_mean_transferred_f1"],
                                                   spec_name(d["spec"])))[0]
    for family,record in selected.items():
        if family=="overall":
            continue
        spec=record["spec"]
        path=args.out/"final"/f"{family}_fold{k}.npz"
        meta=args.out/"final"/f"{family}_fold{k}.json"
        if path.exists() and meta.exists():
            continue
        seed=CONFIG["seed"]+k
        score,result=fit_once(spec,b[spec[1]],y,f,seed)
        _,_,sha=samples(y,f)
        assert result["sample_sha"]==sha and result["fit_sample_seconds"]==60000
        tmp=path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,**{str(n):s for n,s in score.items()})
        tmp.replace(path)
        dump(meta,dict(selection=record,outer=f,**result))
        print("outer",k,family,spec_name(spec),round(result["elapsed_s"],1),flush=True)
    dump(args.out/"final"/f"selection_fold{k}.json",dict(winner=selected["overall"]["spec"],
             inner_mean_ap=selected["overall"]["inner_mean_ap"]))


def main():
    p=argparse.ArgumentParser()
    for name in ("data","psd","contrast","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--fold",type=int,choices=[0,1,2],default=0)
    p.add_argument("--families",nargs="+",choices=FAMILIES,default=FAMILIES)
    p.add_argument("task",choices=["prepare","search","final"])
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if args.task=="prepare":
        prepare(args)
        return
    f=CONFIG["folds"][args.fold]
    y=labels(args.data)
    b=banks(args)
    if args.task=="search":
        per_inner(args,f,b,y)
    else:
        per_final(args,f,b,y)


if __name__=="__main__":
    main()
