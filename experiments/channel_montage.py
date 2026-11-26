"""Controlled channel removal, physical gain, and cross-channel additions on V1."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
from time import perf_counter
import warnings

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "2"

import numpy as np
import pandas as pd
import scipy
from scipy.ndimage import uniform_filter1d
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier

from temporal_queue import CONFIG, labels, samples, validate_scores

NAMES = ("C3_M2","C4_M1","F3_F4","F3_M2","F3_O1","F4_O2","O1_M2","O2_M1",
         "EOG1","EOG2","EMG","ECG")
ALL = tuple(range(12))
GROUPS = {
    "all":ALL, **{f"drop_{name}":tuple(c for c in ALL if c!=i) for i,name in enumerate(NAMES)},
    "EEG_only":tuple(range(8)), "peripheral_only":tuple(range(8,12)),
    "no_eyes":tuple(c for c in ALL if c not in (8,9)),
    "no_eyes_or_heart":tuple(range(8))+(10,),
    "central_chin":(0,1,10), "central_chin_eyes":(0,1,8,9,10),
    "mastoid_chin":(0,1,3,6,7,10), "no_stages":ALL,
}
MORE = ("gain_chin2","gain_eeg2_chin4","scale_chin4","envelope_products",
        "waveform_products","coherence","spatial_mixes","all_interactions")
BASE = dict(loss="log_loss",learning_rate=.065,max_iter=200,max_leaf_nodes=31,
            min_samples_leaf=35,l2_regularization=3.,max_bins=127,
            early_stopping=False,class_weight="balanced")
SCREEN = dict(BASE,max_iter=80,max_leaf_nodes=15,max_bins=63,learning_rate=.1)


def robust(x):
    med = np.median(x,axis=0)
    lo,hi = np.quantile(x,[.25,.75],axis=0)
    return np.clip((x-med)/np.maximum(hi-lo,.05),-12,12).astype(np.float32)


def past(x,seconds):
    pad=np.concatenate([np.repeat(x[:1],seconds,axis=0),x])
    cs=np.concatenate([np.zeros((1,x.shape[1])),np.cumsum(pad,axis=0,dtype=np.float64)])
    return ((cs[seconds:-1]-cs[:-seconds-1])/seconds).astype(np.float32)


def block_cols(channels,width):
    return (np.array(channels)[:,None]*width+np.arange(width)).ravel()


def traces(raw, channels):
    norm = raw.reshape(len(raw),12,10)
    groups = []
    eeg = [i for i in channels if i<8]
    eyes = [i for i in channels if i in (8,9)]
    if eeg:
        groups.append(norm[:,eeg,:].mean(axis=1))
    if eyes:
        groups.append(norm[:,eyes,:][:,:,[0,3]].mean(axis=1))
    if 10 in channels:
        groups.append(norm[:,10,:4])
    if not groups:
        return []
    group=np.column_stack(groups)
    result=[]
    for seconds in (5,15,30,60):
        pre = past(group,seconds)
        after = past(group[::-1],seconds)[::-1]
        result.extend((pre,after,group-pre,group-after))
    return result


def montage(x,name,extra=None):
    channels=GROUPS.get(name,ALL)
    direct=block_cols(channels,10)
    spec=block_cols(channels,6)
    if name in ("all","envelope_products","waveform_products","coherence","spatial_mixes","all_interactions"):
        return x if extra is None else np.column_stack([x,extra]).astype(np.float32)
    if name=="no_stages":
        return np.column_stack([x[:,:120],x[:,126:]])
    raw=x[:,126:246]
    norm=x[:,:120]
    if name.startswith("gain_"):
        gain=np.ones(12)
        gain[10]=2 if name=="gain_chin2" else 4
        if name=="gain_eeg2_chin4":
            gain[:8]=2
        raw=raw.copy()
        v=raw.reshape(len(raw),12,10)
        selected=np.flatnonzero(gain!=1)
        v[:,selected,:4]=np.log1p(np.expm1(v[:,selected,:4])*gain[None,selected,None])
        norm=robust(raw)
    if name=="scale_chin4":
        scaled=x.copy()
        for a,width in ((0,10),(126,10),(502,6),(574,6)):
            scaled[:,a+10*width:a+11*width] *= 4
        # EMG context comprises the last four columns of each 16-column group.
        for a in range(246,502,16):
            scaled[:,a+12:a+16] *= 4
        return scaled
    rebuilt=traces(norm,channels)
    return np.column_stack([norm[:,direct],x[:,120:126],raw[:,direct],*rebuilt,
                            x[:,502+spec],x[:,574+spec]]).astype(np.float32)


def checks(bank):
    a=np.asarray(bank[:3000])
    assert np.array_equal(np.column_stack(traces(a[:,:120],ALL))[:-60],a[:-60,246:502])
    assert np.array_equal(montage(a,"no_stages"),np.delete(a,np.arange(120,126),axis=1))
    for i,name in enumerate(NAMES):
        first=montage(a,f"drop_{name}")
        perturbed=a.copy()
        for start,width in ((0,10),(126,10),(502,6),(574,6)):
            perturbed[:,start+i*width:start+(i+1)*width]=10
        perturbed[:,246:502]=99
        assert np.array_equal(first,montage(perturbed,f"drop_{name}"))
    z=montage(a,"scale_chin4")
    assert np.count_nonzero(a!=z)>0 and np.array_equal(a[:,120:126],z[:,120:126])


def frozen(path,prefix,ys):
    out={}
    for fold in CONFIG["folds"]:
        k=fold["fold"]
        out[k]={}
        for r in fold["calibration"]+fold["validation"]:
            with np.load(path/f"{prefix}_fold{k}_night{r}.npz") as file:
                assert np.array_equal(file["target"],ys[r])
                out[k][r]=file["score"]
    return out


def main():
    p=argparse.ArgumentParser()
    for name in ("data","contrast","catboost","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--estimator",choices=("screen","historical"),default="screen")
    p.add_argument("variants",nargs="+",choices=list(GROUPS)+list(MORE))
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    ys=labels(args.data)
    cached={r:np.load(args.contrast/f"contrast_features_night{r}.npy",mmap_mode="r") for r in ys}
    assert all(v.shape==(len(ys[r]),646) for r,v in cached.items())
    assert tuple(pd.read_csv(args.data/"channels.csv").name)==NAMES
    checks(cached[0])
    cat=frozen(args.catboost,"catboost_control",ys)
    historical=args.estimator=="historical"
    params=BASE if historical else SCREEN
    for name in args.variants:
        started=perf_counter()
        if name=="all_interactions":
            extra={r:np.column_stack([np.load(args.output/f"input_{n}_{r}.npy")
                                      for n in MORE[3:7]]) for r in ys}
        elif name in MORE[3:7]:
            extra={r:np.load(args.output/f"input_{name}_{r}.npy",mmap_mode="r") for r in ys}
        else:
            extra={}
        xs={r:montage(x,name,extra.get(r)) for r,x in cached.items()}
        models, scores, logged_warnings=[],{},[]
        for fold in CONFIG["folds"]:
            k=fold["fold"]
            masks,seed,sha=samples(ys,fold)
            x=np.concatenate([xs[r][mask] for r,mask in masks.items()])
            y=np.concatenate([ys[r][mask] for r,mask in masks.items()])
            assert len(x)==len(y)==60000 and np.isfinite(x).all()
            # Match the historical fit order as well as the exact selected rows.
            ordered=np.random.default_rng(seed).choice(sum(len(ys[r]) for r in masks),60000,replace=False)
            inverse=np.argsort(np.argsort(ordered))
            model=HistGradientBoostingClassifier(random_state=seed,**params)
            tick=perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model.fit(x[inverse],y[inverse])
                scores[k]={r:uniform_filter1d(model.predict_proba(xs[r])[:,1],5,mode="nearest")
                            for r in fold["calibration"]+fold["validation"]}
            logged_warnings.extend(str(w.message) for w in caught)
            models.append(dict(fold=k,seed=seed,fit_rows=len(y),positive_rows=int(y.sum()),
                               sample_sha256=sha,wall_s=perf_counter()-tick))
            print(args.estimator,name,"fold",k,round(perf_counter()-tick,1),flush=True)
        file=f"{args.estimator}_{name}"
        for k,nights in scores.items():
            for r,score in nights.items():
                np.savez_compressed(args.output/f"{file}_fold{k}_night{r}.npz",score=score)
        note=dict(variant=name,channels=[NAMES[c] for c in GROUPS.get(name,ALL)],stages=name!="no_stages",
                  input_count=xs[0].shape[1],offline=True,estimator=model.get_params(),fits=models,
                  warnings=logged_warnings,versions=dict(python=platform.python_version(),
                  sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),elapsed_s=perf_counter()-started)
        validate_scores(file,scores,ys,args.output,note)
        blend={k:{r:.5*s+.5*cat[k][r] for r,s in nights.items()} for k,nights in scores.items()}
        validate_scores(file+"_blend",blend,ys,args.output,dict(note,weights=[.5,.5],frozen="catboost_control"))
        if historical and name=="all":
            expected=frozen(args.contrast,"contrast",ys)
            assert all(np.allclose(v,expected[k][r],atol=1e-12,rtol=1e-12)
                       for k,nights in scores.items() for r,v in nights.items())


if __name__=="__main__":
    main()
