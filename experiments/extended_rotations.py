"""Use four predeclared whole-night splits to stress-test matched controls."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from extended_grid import dump, infer, uniform_arrays
from extended_decoding import check as check_decoder, decode, learn_cut, load as decoder
from channel_fusion import robust_cut
from channel_montage import BASE
from channel_unet import UNet, check as unet_check, fit as unet_fit, predict as unet_predict
from temporal_queue import (
    CONFIG, QueueNet, calibrate, fit as queue_fit, labels, samples, score_night, stats,
)

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
import torch

SOURCE=Path(__file__).resolve().parents[1]/"configs/cv_extended_rotations.json"
PROTOCOL=json.loads(SOURCE.read_text())
TREE=("hgb","catboost")
DEEP_CPU=("queue0","queue1000","queue2000")
DEEP_GPU=("unet",)
ALL=TREE+DEEP_CPU+DEEP_GPU


def save(path,scores,detail):
    tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,**{str(r):v for r,v in scores.items()})
    tmp.replace(path)
    dump(path.with_suffix(".json"),detail)


def task(args,protocol,k,kind,y):
    split=PROTOCOL["protocols"][protocol][k]
    process=args.out/"rotations"/protocol
    process.mkdir(exist_ok=True,parents=True)
    assert set(split["fit"]+split["calibration"]+split["validation"])==set(y)
    rset=split["calibration"]+split["validation"]
    fold_seed=CONFIG["seed"]+k
    x={r:np.load(args.contrast/f"contrast_features_night{r}.npy",mmap_mode="r") for r in y}
    parts=TREE+DEEP_CPU if kind=="cpu" else DEEP_GPU
    uniforms=None
    standardized=None
    for name in parts:
        path=process/f"{name}_fold{k}.npz"
        if path.exists() and path.with_suffix(".json").exists():
            continue
        started=perf_counter()
        if name in TREE:
            if uniforms is None:
                uniforms=uniform_arrays(x,y,split["fit"],fold_seed)
            rows,target,sha=uniforms
            if name=="hgb":
                net=HistGradientBoostingClassifier(random_state=fold_seed,**BASE)
                net.fit(rows,target)
                p={r:infer(net,x[r]) for r in rset}
            else:
                net=CatBoostClassifier(loss_function="Logloss",auto_class_weights="Balanced",
                    l2_leaf_reg=3.,thread_count=2,verbose=False,allow_writing_files=False,
                    task_type="CPU",iterations=600,depth=6,learning_rate=.06,random_seed=fold_seed)
                net.fit(rows[:,:502],target)
                p={r:infer(net,x[r][:,:502]) for r in rset}
            meta=dict(estimator=net.get_params())
        else:
            if standardized is None:
                masks,seed,sha=samples(y,split)
                assert seed==fold_seed and sum(m.sum() for m in masks.values())==60000
                rows=np.concatenate([x[r][m] for r,m in masks.items()])
                mean=rows.mean(0,dtype=np.float64)
                std=np.maximum(rows.std(0,dtype=np.float64),.05)
                standardized={r:np.clip((a-mean)/std,-12,12).astype(np.float32) for r,a in x.items()}
            if name=="unet":
                torch.manual_seed(fold_seed)
                net=UNet(646).to(args.device)
                train=unet_fit(net,standardized,y,masks,fold_seed)
                net.eval()
                unet_check(net,646)
                p={r:unet_predict(net,standardized[r]) for r in rset}
                meta=dict(loss=train,optimization_seed=fold_seed,device=args.device,
                          estimator="original 12-epoch all-channel U-Net")
            else:
                model_seed=fold_seed+int(name.removeprefix("queue"))
                torch.manual_seed(model_seed)
                net=QueueNet(646,(1,2,4,8,16),True)
                meta=queue_fit(net,standardized,y,masks,model_seed,20,True)
                net.eval()
                p={r:score_night(net,standardized[r]) for r in rset}
                meta.update(optimization_seed=model_seed,device="cpu",estimator="original 20-epoch queue")
        assert all(len(v)==len(y[r]) and np.isfinite(v).all() for r,v in p.items())
        save(path,p,dict(split=split,fit_rows=60000,sample_hash=sha,elapsed_s=perf_counter()-started,**meta))
        print("rotation",protocol,k,name,round(perf_counter()-started,1),flush=True)


def evaluate(args,protocol,y):
    result={}
    splits=PROTOCOL["protocols"][protocol]
    out=args.out/"rotations"/protocol
    names=("contrast","queue","queue_unet","queue_unet_hyst","queue_unet_interval","queue_hyst")
    frames={n:[] for n in names}
    details={n:[] for n in names}
    fn,_=decoder(out)
    check_decoder(fn)
    for f in splits:
        k=f["fold"]
        rset=f["calibration"]+f["validation"]
        curves={}
        for name in ALL:
            with np.load(out/f"{name}_fold{k}.npz") as d:
                curves[name]={int(r):d[r].astype(float) for r in d.files}
        contrast={r:.5*(curves["hgb"][r]+curves["catboost"][r]) for r in rset}
        queue={r:.75*contrast[r]+.25*np.mean([curves[n][r] for n in DEEP_CPU],axis=0) for r in rset}
        rich={r:.9*queue[r]+.1*curves["unet"][r] for r in rset}
        by_model={"contrast":(contrast,None),"queue":(queue,None),"queue_unet":(rich,None),
                  "queue_unet_hyst":(rich,.5),"queue_unet_interval":(rich,(2,24,1.)),
                  "queue_hyst":(queue,.5)}
        for name,(bank,params) in by_model.items():
            c=f["calibration"][0]
            if params is None:
                cut=(calibrate if name=="contrast" else robust_cut)(y[c],bank[c])
            else:
                cut,calibration_f1=learn_cut(bank[c],y[c],params,fn)
            prediction=[]
            for r in f["validation"]:
                score=bank[r]
                if params is None:
                    flag=score>=cut
                else:
                    logits=np.ascontiguousarray(logit(np.clip(score,1e-6,1-1e-6)))
                    flag=decode(logits,logit(np.clip(cut,1e-6,1-1e-6)),params,fn)
                t=pd.DataFrame(dict(record=r,second=np.arange(len(y[r])),fold=k,target=y[r],
                               score=score,prediction=flag.astype(np.int8),threshold=cut))
                frames[name].append(t)
                prediction.append(t)
            details[name].append(dict(**f,cutoff=cut,fit_rows=60000,decoder=params,**stats(pd.concat(prediction))))
    for name,parts in frames.items():
        frame=pd.concat(parts).sort_values(["record","second"])
        assert len(frame)==281520 and not frame.duplicated(["record","second"]).any()
        frame.to_csv(out/(name+"_predictions.csv"),index=False)
        result[name]=dict(pooled=stats(frame),folds=details[name],
                          per_night={str(r):stats(g) for r,g in frame.groupby("record")})
        print(protocol,name,round(result[name]["pooled"]["f1"],6),flush=True)
    dump(out/"summary.json",dict(protocol=protocol,split_file_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                              models=result))


def main():
    p=argparse.ArgumentParser()
    for key in ("data","contrast","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--protocol",required=True,choices=PROTOCOL["protocols"])
    p.add_argument("--fold",type=int,choices=range(5),default=0)
    p.add_argument("--device",choices=("mps","cpu"),default="mps")
    p.add_argument("task",choices=("cpu","gpu","aggregate"))
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    y=labels(args.data)
    if args.task=="aggregate":
        evaluate(args,args.protocol,y)
    else:
        task(args,args.protocol,args.fold,args.task,y)


if __name__=="__main__":
    main()
