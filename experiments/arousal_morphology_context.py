"""Post-diagnostic comparison of trailing vs centred temporal context."""
import argparse
import json
from pathlib import Path

from arousal_morphology import FS, HGB, band_power, evaluate, normalize, power_per_second, ranges
import numpy as np
import pandas as pd
from scipy.fft import rfftfreq


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    ys, windows, stages = {}, {}, {}
    hyp = pd.read_csv(args.data/"hypnograms.csv")
    for r in range(10):
        ys[r] = np.load(args.data/f"target_{r}.npy").astype(bool)
        bands = band_power(power_per_second(args.data,r,args.output),rfftfreq(FS,1/FS))
        windows[r] = normalize(bands,"past30").reshape(len(bands),-1)
        h = hyp[hyp.record==r]
        s = h.stage.to_numpy()[np.searchsorted(h.start_s,np.arange(len(bands)),side="right")-1]
        stages[r] = s[:,None]==np.arange(-1,5)
    results = {}
    for method in ("trailing","centered"):
        matrices = {}
        for r, bands in windows.items():
            i = np.arange(len(bands))
            context = []
            for length in (3,5,15):
                a = i-length+1 if method=="trailing" else i-length//2
                context.append(ranges(bands,a,a+length))
            matrices[r] = np.column_stack([bands,*context,stages[r]])
        name = "past30_context_"+method
        results[name] = evaluate(name,ys,args.output,matrices=matrices,params=dict(
            background="past30",context=method,lengths_s=[3,5,15],lookahead_s=int(method=="centered")*7,
            channels=list(range(12)),stage=True,estimator=HGB))
        if method == "trailing":
            smoothed = name+"_probability_trailing3"
            results[smoothed] = evaluate(smoothed,ys,args.output,matrices=matrices,
                smooth_trailing=3,params=dict(background="past30",context=method,lengths_s=[3,5,15],
                    probability_trailing_s=3,lookahead_s=0,channels=list(range(12)),stage=True,estimator=HGB))
    (args.output/"context.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__ == "__main__":
    main()
