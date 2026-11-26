"""Retest vision prompting and forecasting on autonomous candidate windows."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from channel_montage import frozen
from queue_candidates import dsp_peaks, usable
from temporal_queue import CONFIG, labels, calibrate, metrics, spectral
from arousal_morphology_pilots import SMOLVLM, TIMESTRAL, spectrum, spectrum_image

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
import torch
import transformers
from transformers import AutoModelForImageTextToText, AutoProcessor


def visual(db):
    device="mps" if torch.backends.mps.is_available() else "cpu"
    pre=AutoProcessor.from_pretrained(SMOLVLM[0],revision=SMOLVLM[1],use_fast=False,local_files_only=True)
    pre.image_processor.size={"longest_edge":512}
    pre.image_processor.do_image_splitting=False
    net=AutoModelForImageTextToText.from_pretrained(SMOLVLM[0],revision=SMOLVLM[1],
                    local_files_only=True).eval().to(device)
    query=[{"role":"user","content":[{"type":"image"},{"type":"text","text":
           "This is a sleep EEG spectrogram. Time runs left to right and low frequencies are at the bottom. "
           "Bright regions are stronger than the earlier baseline. Is a sustained broadband power increase "
           "visible around the center? Respond A for yes or B for no."}]}]
    prompt=pre.apply_chat_template(query,add_generation_prompt=True)
    token=[pre.tokenizer.encode(letter,add_special_tokens=False) for letter in ("A","B")]
    assert all(len(t)==1 for t in token)
    scores=[]
    with torch.inference_mode():
        for i in range(0,len(db),4):
            images=[[spectrum_image(x,False)] for x in db[i:i+4]]
            x=pre(text=[prompt]*len(images),images=images,padding=True,return_tensors="pt").to(device)
            probs=net(**x,logits_to_keep=1).logits[:,0,[i[0] for i in token]].softmax(-1)
            scores.extend(probs[:,0].cpu().tolist())
            if len(scores)%64==0:
                print("SmolVLM",len(scores),"/",len(db),flush=True)
    return np.array(scores),device


def forecast(context,future):
    from timestral import TimestralForecaster
    net=TimestralForecaster.from_pretrained(TIMESTRAL[0],revision=TIMESTRAL[1],local_files_only=True)
    denom=np.maximum(context.std(axis=-1),1)
    errors=[]
    for i in range(0,len(context),16):
        y=net.forecast(context[i:i+16],prediction_length=future.shape[-1])
        errors.append(np.mean(abs(future[i:i+16]-np.asarray(y.median))/denom[i:i+16,:,None],axis=(1,2)))
    trailing=np.mean(abs(future-context[...,-1:])/denom[...,None],axis=(1,2))
    return np.concatenate(errors),trailing


def main():
    cli=argparse.ArgumentParser()
    for name in ("data","contrast","output","psd"):
        cli.add_argument("--"+name,type=Path,required=True)
    args=cli.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    started=perf_counter()
    ys=labels(args.data)
    base=frozen(args.contrast,"contrast_blend",ys)
    rng=np.random.default_rng(42)
    rows,raw,context,future=[],[],[],[]
    for fold in CONFIG["folds"]:
        k=fold["fold"]
        for r in fold["calibration"]+fold["validation"]:
            psd=np.load(args.psd/f"psd_{r}.npy",mmap_mode="r")
            a=np.union1d(dsp_peaks(psd),find_peaks(base[k][r],height=.15,distance=5)[0])
            a=a[usable(a,len(psd))&(a>=20)]
            a=np.sort(rng.choice(a,32,replace=False))
            v=spectral(psd[...,:36])[:,:72].reshape(-1,12,6)
            eeg=v[:,[0,1]].mean(axis=1)
            series=np.column_stack([eeg[:,0],eeg[:,1],eeg[:,2:4].mean(axis=1),
                          eeg[:,4:].mean(axis=1),v[:,10,:2].mean(axis=1),v[:,10,4:].mean(axis=1)]).T
            signal=np.load(args.data/f"signal_{r}.npy",mmap_mode="r")
            for t in a:
                context.append(series[:,t-20:t])
                future.append(series[:,t:t+4])
                raw.append(signal[:,(t-6)*250:(t+6)*250].copy())
                rows.append((k,r,t,int(ys[r][t]),r in fold["calibration"]))
    frame=pd.DataFrame(rows,columns=["fold","record","anchor","target","calibration"])
    db,t=spectrum(np.stack(raw))
    numeric=np.sqrt(np.mean(db[...,(t>=6)&(t<10)].mean(axis=-1)**2,axis=(1,2)))
    tick=perf_counter()
    timestral,persistence=forecast(np.stack(context),np.stack(future))
    ts_wall=perf_counter()-tick
    print("Timestral complete",ts_wall,flush=True)
    tick=perf_counter()
    smol,device=visual(db)
    smol_wall=perf_counter()-tick
    scores={"band_distance":numeric,"timestral_spectral":timestral,"smolvlm":smol,"persistence":persistence}
    result={}
    for name,p in scores.items():
        cv=[]
        for k,rows in frame.assign(score=p).groupby("fold"):
            cal=rows[rows.calibration]
            test=rows[~rows.calibration].copy()
            cutoff=calibrate(cal.target.to_numpy(),cal.score.to_numpy())
            test["prediction"]=(test.score>=cutoff).astype(np.int8)
            test["threshold"]=cutoff
            cv.append(test)
        out=pd.concat(cv)
        out.to_csv(args.output/f"pilot_{name}_predictions.csv",index=False)
        result[name]=dict(pooled=metrics(out.target,out.prediction,out.score),
                         folds=[dict(fold=k,threshold=g.threshold.iloc[0],
                                     **metrics(g.target,g.prediction,g.score)) for k,g in out.groupby("fold")])
        print(name,result[name]["pooled"],flush=True)
    result["metadata"]=dict(total_rows=len(frame),infer_smol_wall_s=smol_wall,smol_device=device,
                 infer_timestral_wall_s=ts_wall,elapsed_s=perf_counter()-started,torch=torch.__version__,
                 transformers=transformers.__version__,seed=42,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.output/"candidate_pilots.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
