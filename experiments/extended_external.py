"""Compact Beacon-only models and blinded cross-site transfer evaluation."""
import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import product
import json
from pathlib import Path
from time import perf_counter

from extended_grid import BANDS, dump, infer, uniform_arrays
from temporal_queue import labels
from channel_montage import past, robust
from channel_fusion import robust_cut

import numpy as np
import pandas as pd
from scipy.fft import rfft
from scipy.signal import resample_poly
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score
import wfdb

SOURCE_CHANNELS=("C3-M2","C4-M1","Chin1-Chin2")
STAGES={"W":0,"N1":1,"N2":2,"N3":3,"N4":3,"R":4,"REM":4}
MODES=("mixed","normalized","bands")
TAPER=np.hanning(250).astype(np.float32)


def seconds(signal):
    assert signal.ndim==2 and signal.shape[0]==3 and signal.shape[1]%250==0
    n=signal.shape[1]//250
    out=np.empty((n,3,10),dtype=np.float32)
    for i in range(0,n,1024):
        end=min(i+1024,n)
        x=signal[:,i*250:end*250].reshape(3,-1,250)
        z=(x-x.mean(axis=-1,keepdims=True))*TAPER
        power=abs(rfft(z,workers=2))**2
        pieces=[np.log1p(x.std(axis=-1)),np.log1p(np.sqrt((x*x).mean(axis=-1))),
                np.log1p(np.ptp(x,axis=-1)),np.log1p(abs(np.diff(x,axis=-1)).mean(axis=-1))]
        total=power[...,1:35].sum(axis=-1)+1e-12
        pieces += [np.log10(power[...,l:h].sum(axis=-1)/total+1e-6) for l,h in BANDS]
        out[i:end]=np.stack(pieces,axis=-1).transpose(1,0,2)
    assert np.isfinite(out).all()
    return out


def features(raw,stage,nch,mode):
    arr=raw[:,:nch,4:] if mode=="bands" else raw[:,:nch,:]
    x=arr.reshape(len(raw),-1)
    norm=robust(x)
    pieces=[norm,stage[:,None]==np.arange(-1,5)]
    if mode=="mixed":
        pieces.append(x)
    for width in (5,15,30,60):
        a=past(norm,width)
        b=past(norm[::-1],width)[::-1]
        pieces.extend((a,b,norm-a,norm-b))
    result=np.column_stack(pieces).astype(np.float32)
    assert np.isfinite(result).all()
    return result


def annotations(samples,notes,n):
    center=np.arange(n)*200+100
    stage=np.full(n,-1,dtype=np.int8)
    y=np.zeros(n,dtype=bool)
    active=defaultdict(list)
    audit=Counter()
    for s,note in zip(samples,notes,strict=True):
        note=note.strip()
        if note in STAGES:
            stage[np.searchsorted(center,s):]=STAGES[note]
        elif note.startswith("(arousal_"):
            active[note[1:]].append(s)
        elif note.startswith("arousal_") and note.endswith(")"):
            kind=note[:-1]
            if not active[kind]:
                audit["unmatched_close"]+=1
                continue
            start=active[kind].pop(0)
            a,b=np.searchsorted(center,[start,s])
            if start>=s:
                audit["empty_interval"]+=1
                continue
            y[a:b]=True
            audit[kind]+=1
    audit["unmatched_open"]=sum(map(len,active.values()))
    assert (stage>=0).any()
    return y,stage,dict(audit)


def make_external(args):
    manifest=json.loads((args.external/"manifest.json").read_text())
    for name in manifest["records"]:
        path=args.external/name/name
        cache=path.parent/"seconds.npz"
        if cache.exists():
            continue
        h=wfdb.rdheader(str(path))
        assert h.fs==200 and all(n in h.sig_name for n in SOURCE_CHANNELS)
        channels=[h.sig_name.index(n) for n in SOURCE_CHANNELS]
        assert all(h.units[k]=="uV" for k in channels)
        n=h.sig_len//200
        record=wfdb.rdrecord(str(path),sampto=n*200,channels=channels,return_res=32)
        assert tuple(record.sig_name)==SOURCE_CHANNELS
        assert np.isfinite(record.p_signal).all()
        a=wfdb.rdann(str(path),"arousal")
        assert a.fs==200
        target,stage,audit=annotations(a.sample,a.aux_note,n)
        data=resample_poly(record.p_signal.T,5,4,axis=-1).astype(np.float32)
        assert data.shape==(3,n*250)
        raw=seconds(data)
        tmp=cache.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,raw=raw,stage=stage,target=target)
        tmp.replace(cache)
        dump(path.parent/"annotation_audit.json",audit)
        print("External prepared",name,n,flush=True)
    return manifest


def summary(y,p,cutoff):
    pred=p>=cutoff
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(seconds=len(y),positive=int(y.sum()),f1=f1_score(y,pred,zero_division=0),
                recall=recall_score(y,pred,zero_division=0),precision=precision_score(y,pred,zero_division=0),
                average_precision=float(average_precision_score(y,p)) if y.any() else None,
                tp=int(tp),fp=int(fp),fn=int(fn),tn=int(tn))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--external",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    start=perf_counter()
    y=labels(args.data)
    hrs=pd.read_csv(args.data/"hypnograms.csv")
    stage,raw={},{}
    for r,t in y.items():
        h=hrs[hrs.record==r]
        stage[r]=h.stage.to_numpy()[np.searchsorted(h.start_s,np.arange(len(t)),side="right")-1]
        x=np.load(args.data/f"signal_{r}.npy",mmap_mode="r")
        raw[r]=seconds(x[[0,1,10]])
    manifest=make_external(args)
    results={}
    for nch,mode in product((2,3),MODES):
        name=f"transfer_{nch}ch_{mode}"
        reference={r:features(raw[r],stage[r],nch,mode) for r in y}
        x,t,sha=uniform_arrays(reference,y,list(range(9)),42)
        net=HistGradientBoostingClassifier(max_iter=220,max_leaf_nodes=31,learning_rate=.06,
                min_samples_leaf=35,l2_regularization=3,max_bins=127,early_stopping=False,
                class_weight="balanced",random_state=42)
        net.fit(x,t)
        pred=infer(net,reference[9])
        cut=robust_cut(y[9],pred)
        audit,nights,hold_y,hold_pred={},{},[],[]
        for record in manifest["records"]:
            root=args.external/record
            with np.load(root/"seconds.npz") as d:
                keep=d["stage"]>=0
                feat=features(d["raw"],d["stage"],nch,mode)
                score=infer(net,feat)[keep]
                target=d["target"][keep]
            hold_y.append(target)
            hold_pred.append(score)
            nights[record]=summary(target,score,cut)
            audit[record]=json.loads((root/"annotation_audit.json").read_text())
            np.savez_compressed(root/f"{name}_predictions.npz",score=score,target=target,cutoff=cut)
        results[name]=dict(estimator=net.get_params(),fit_sample_sha256=sha,n_fit=len(t),fit_nights=list(range(9)),
                    calibration_night=9,cutoff=cut,beacon_calibration=summary(y[9],pred,cut),
                    external_pooled=summary(np.concatenate(hold_y),np.concatenate(hold_pred),cut),
                    external_nights=nights)
        print(name,round(results[name]["external_pooled"]["f1"],5),flush=True)
    dump(args.out/"external_summary.json",dict(
           protocol="paired transfer once, no fitting or calibration on external patients",
           results=results,annotation_counts=audit,manifest=manifest,wfdb=wfdb.__version__,
           source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           elapsed_s=perf_counter()-start))


if __name__=="__main__":
    main()
