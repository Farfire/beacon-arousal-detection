"""Supplementary causal controls and batch-one runtime checks."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from arousal_morphology import (
    CONFIG, FS, HGB, band_power, evaluate, normalize, peak_score, power_per_second,
    ranges, spectral_peaks,
)
import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq
from sklearn.ensemble import HistGradientBoostingClassifier


def persistence(scores):
    return np.minimum(scores,np.r_[0,scores[:-1]])


def since_alert(psd,count):
    i = np.arange(len(psd))
    trigger = persistence(peak_score(psd,"short",count)) >= 3
    ended = np.r_[False,trigger[:-1] & ~trigger[1:]]
    reset = np.maximum.accumulate(np.where(ended,i,0))
    lo = np.where(i-2-reset >= 4,reset,i-12)
    ref = spectral_peaks(ranges(psd,lo,i-2),count)
    current = spectral_peaks(ranges(psd,i-2,i+1),count)
    distance = abs(current[..., :,None]-ref[...,None,:])
    distance = np.where(ref[...,None,:] >= 0,distance,0)
    distance = np.where(current >= 0,distance.min(axis=-1),0)
    changed = np.sort(np.minimum(distance,8),axis=-1)[...,(0 if count == 1 else -2)]
    scores = np.partition(changed,-2,axis=1)[:,-2].astype(np.float32)
    scores[:3] = 0
    return persistence(scores)


def benchmark(data, banks, ys, stages, with_stage, output):
    night = 0
    params = CONFIG["folds"][0]
    rng = np.random.default_rng(CONFIG["seed"])
    keep = np.concatenate([ys[r] for r in params["fit"]])
    sample = rng.choice(len(keep),CONFIG["max_fit_seconds"],replace=False)
    matrices = {r:np.column_stack([b,stages[r]]) if with_stage else b for r,b in banks.items()}
    model = HistGradientBoostingClassifier(random_state=CONFIG["seed"],**HGB)
    model.fit(np.concatenate([matrices[r] for r in params["fit"]])[sample],keep[sample])
    block = np.load(data/f"signal_{night}.npy",mmap_mode="r")
    indices = np.linspace(2000,len(ys[night])-1400,8,dtype=int)
    w = np.hanning(FS).astype(np.float32)
    f = rfftfreq(FS,1/FS)

    def raw_band(x):
        return band_power(abs(rfft((x-x.mean(axis=-1,keepdims=True))*w,workers=1))**2*
                          (2/(FS*(w**2).sum())),f)

    timings = []
    checks = []
    for start in indices:
        chunks = np.ascontiguousarray(block[:,(start-33)*FS:(start+100)*FS].reshape(12,-1,FS)
                                      .transpose(1,0,2))
        ring = raw_band(chunks[:33]).astype(np.float64)
        accum = ring[:30].sum(axis=0)
        for sec in range(100):
            k = sec+33
            tick = perf_counter()
            band = raw_band(chunks[k])
            t_fft = perf_counter()
            # Previous window now [k-32,k-2); guard interval excludes its two newest seconds.
            accum += ring[(k-3)%33]-ring[(k-33)%33]
            row = (band-accum/30).astype(np.float32).reshape(1,-1)
            ring[k%33] = band
            if with_stage:
                row = np.column_stack((row,stages[night][start+sec:start+sec+1]))
            t_feat = perf_counter()
            score = model.predict_proba(row)[0,1]
            t_model = perf_counter()
            repeated = raw_band(chunks[k-32:k+1])
            repeated_row = repeated[-1]-repeated[:30].astype(np.float64).mean(0)
            naive = perf_counter()-t_model
            timings.append((t_fft-tick,t_feat-t_fft,t_model-t_feat,t_model-tick,naive))
            expected = matrices[night][start+sec]
            checks.append(float(np.max(abs(expected-row[0]))))
            assert np.allclose(repeated_row.reshape(-1),row[0,:72],rtol=1e-5,atol=3e-5)
            assert np.allclose(expected,row[0],rtol=1e-5,atol=3e-5)
            assert np.isfinite(score)
    results = {name:dict(median_ms=float(np.median(col)*1e3),
                          p95_ms=float(np.quantile(col,.95)*1e3))
               for name,col in zip(("new_psd","background","batch1_hgb","incremental_full_wall",
                                    "recompute_33_s_feature"),np.array(timings).T)}
    results["specification"] = dict(window_s=1,hop_s=1,record=night,decisions=len(timings),
                                    max_batch_feature_abs_diff=max(checks), with_stage=with_stage,
                                    feature_interval_end_ms=1000, new_seconds_per_decision=1)
    return results


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--data",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args = cli.parse_args()
    ys, bands, stages, scores = {}, {}, {}, {}
    hyp = pd.read_csv(args.data/"hypnograms.csv")
    for r in range(10):
        ys[r] = np.load(args.data/f"target_{r}.npy").astype(bool)
        original = power_per_second(args.data,r,args.output)
        h = hyp[hyp.record==r]
        s = h.stage.to_numpy()[np.searchsorted(h.start_s,np.arange(len(ys[r])),side="right")-1]
        stages[r] = s[:,None] == np.arange(-1,5)
        db = band_power(original,rfftfreq(FS,1/FS))
        bands[r] = normalize(db,"past30").reshape(len(db),-1)
        psd = original[:,:8,1:36]
        for count in (1,5):
            for ref in ("short","hour","start","since_alert"):
                key = f"peak{count}_{ref}_persistence"
                tick = perf_counter()
                seq = since_alert(psd,count) if ref == "since_alert" else persistence(peak_score(psd,ref,count))
                scores.setdefault(key,{})[r] = (seq,perf_counter()-tick)
    runtime = {name:benchmark(args.data,bands,ys,stages,with_stage,args.output)
               for name,with_stage in (("with_hypnogram",True),("no_hypnogram",False))}
    runs = {"past30_no_hypnogram":evaluate("past30_no_hypnogram",ys,args.output,
                      matrices=bands,params=dict(background="past30",stage=False,
                                                  estimator=HGB,channels=list(range(12))))}
    for name,records in scores.items():
        runs[name] = evaluate(name,ys,args.output,scores={r:records[r][0] for r in ys},
                    params=dict(method=name,channel_votes=2,persistent_seconds=2,
                                prereference_alert_threshold_hz=3,
                                feature_wall_seconds=sum(v[1] for v in records.values())))
    (args.output/"runtime.json").write_text(json.dumps(dict(runtime=runtime,runs=runs),indent=2)+"\n")


if __name__ == "__main__":
    main()
