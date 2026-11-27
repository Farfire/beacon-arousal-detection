"""Measure batch-one latency and render the exact model input transforms."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from dino_adaptation import Tail, paint, pref
from queue_candidates import MODEL_ID, REVISION, AutoImageProcessor, AutoModel, images
from temporal_queue import intervals

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--plot-only",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(2)
    y=np.load(args.data/"target_0.npy")
    signal=np.load(args.data/"signal_0.npy",mmap_mode="r")
    chosen=[(l,h) for l,h in intervals(y) if 4<=h-l<=8 and 29<l<len(y)-10]
    examples=chosen[::max(1,len(chosen)//3)][:3]
    anchors=np.array([(a+b)//2 for a,b in examples])
    modes=("raw","past","robust","smooth")
    shown={mode:paint(signal,anchors,mode)[0][:,0] for mode in modes}
    fig,ax=plt.subplots(len(anchors),len(modes),figsize=(14.5,7),sharex=True,sharey=True,layout="constrained")
    fig.suptitle("Three Beacon events on C4–M1, before and after background subtraction")
    for i,(start,end) in enumerate(examples):
        for j,mode in enumerate(modes):
            vals=shown[mode][i]
            if mode=="raw":
                vals=2*vals-6
            vu=(-28,18) if mode=="raw" else (-12,12)
            im=ax[i,j].imshow(vals,origin="lower",aspect="auto",extent=(-5,5,1,34.5),
                       vmin=vu[0],vmax=vu[1],cmap="magma" if mode=="raw" else "RdBu_r")
            for t in (start-anchors[i],end-anchors[i]):
                if -5<t<5:
                    ax[i,j].axvline(t,color="#00a99a",ls="--",lw=1.2)
            if i==0:
                ax[i,j].set_title(dict(raw="Raw log power",past="Recent mean subtracted",
                                      robust="Earlier median subtracted",smooth="Earlier median + 3×3 filter")[mode])
            if j==0:
                ax[i,j].set_ylabel("Frequency (Hz)")
            if i==len(anchors)-1:
                ax[i,j].set_xlabel("Seconds relative to crop center")
                fig.colorbar(im,ax=ax[:,j],shrink=.55,label="dB" if mode=="raw" else "Difference (dB)")
    fig.supxlabel("Teal lines mark the annotated start and end. Spectrogram frames use a 2 s window. Beacon night 0.",fontsize=9)
    fig.savefig(args.out/"background_comparison.png",dpi=155)
    plt.close(fig)
    if args.plot_only:
        return

    device="mps" if torch.backends.mps.is_available() else "cpu"
    m=AutoModel.from_pretrained(MODEL_ID,revision=REVISION,local_files_only=True).eval().to(device)
    pre=AutoImageProcessor.from_pretrained(MODEL_ID,revision=REVISION,use_fast=False,local_files_only=True)
    t=Tail(m,"lora",108).eval().to(device)
    state=torch.load(args.out/"folds/dino_past_lora_0.pt",map_location="cpu",weights_only=False)
    t.load_state_dict(state["model"])
    bench=[]
    for n,a in enumerate(np.linspace(500,len(y)-20,70,dtype=int)):
        start=perf_counter()
        x,num=paint(signal,np.array([a]),"past")
        pixels=pre(images=images(x),return_tensors="pt").pixel_values
        done_render=perf_counter()
        with torch.inference_mode():
            z=pref(m,pixels.to(device))
            score=t(z,torch.from_numpy((num-state["mean"])/state["std"]).to(device)).sigmoid().cpu()
            assert torch.isfinite(score).all()
        done=perf_counter()
        if n>=6:
            bench.append((1000*(done_render-start),1000*(done-done_render),1000*(done-start)))
    arr=np.array(bench)
    per=dict(device=device,windows=len(arr),reference="past LoRA, batch one",hardware="local Mac",
             stages={name:dict(median_ms=float(np.median(arr[:,i])),p95_ms=float(np.quantile(arr[:,i],.95)))
                     for i,name in enumerate(("render","model","total"))})
    (args.out/"batch_one_latency.json").write_text(json.dumps(per,indent=2)+"\n")
    print(json.dumps(per,indent=2))


if __name__=="__main__":
    main()
