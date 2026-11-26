"""DINOv2 and spectral rescoring at autonomous candidates on whole nights."""
import json
from pathlib import Path
import time

from temporal_queue import CONFIG, arguments, frozen, intervals, labels, samples, spectral, validate_scores

import matplotlib
import numpy as np
from scipy.signal import find_peaks, stft
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from PIL import Image
import torch
import transformers
from transformers import AutoImageProcessor, AutoModel

MODEL_ID = "facebook/dinov2-small"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
CHANNELS = (1,7,10)
FREQ_BANDS = ((1,4),(4,8),(8,12),(12,16),(16,25),(25,35))


def usable(a,n):
    return (a>=6)&(a<=n-6)


def dsp_peaks(psd):
    db = spectral(psd[...,:36])[:,144:].reshape(-1,12,6)
    change = np.sqrt(np.mean(db[:,CHANNELS,2:]**2,axis=(1,2)))
    smooth = np.convolve(change,[.25,.5,.25],mode="same")
    anchors = find_peaks(smooth,height=np.quantile(smooth,.94),distance=5)[0]
    return anchors[usable(anchors,len(psd))]


def fit_anchors(anchors,masks,seed):
    rng = np.random.default_rng(seed)
    out = {}
    for r,mask in masks.items():
        eligible = np.flatnonzero(mask)
        eligible = eligible[usable(eligible,len(mask))]
        neighbors = anchors[r][:,None]+np.array([0,-1,1])
        valid = mask[neighbors] & usable(neighbors,len(mask))
        center = neighbors[np.arange(len(neighbors)),valid.argmax(axis=1)]
        support = np.unique(center[valid.any(axis=1)])
        random = rng.choice(np.setdiff1d(eligible,support),64,replace=False)
        out[r] = np.union1d(support,random)
        assert mask[out[r]].all()
    return out


def vectorized_spectra(signal, anchors):
    windows = np.stack([signal[list(CHANNELS),(a-6)*250:(a+6)*250] for a in anchors])
    f,t,z = stft(windows,fs=250,nperseg=500,noverlap=450,detrend="constant",
                 scaling="psd",boundary=None,padded=False)
    keep = (f>=1)&(f<35)
    power = np.maximum(2*abs(z[:,:,keep])**2,1e-12)
    db = 10*np.log10(power)
    relative = db-db[...,t<4.5].mean(axis=-1,keepdims=True)
    band = np.stack([10*np.log10(power[:,:,(f[keep]>=a)&(f[keep]<b)].sum(axis=2))
                    for a,b in FREQ_BANDS],axis=-1)
    band -= band[:,:,t<4.5].mean(axis=2,keepdims=True)
    pieces = []
    for l,r in ((4,6),(6,8),(8,10)):
        d = band[:,:,(t>=l)&(t<r)]
        pieces.extend((d.mean(axis=2),d.max(axis=2)))
    template = np.column_stack([p.reshape(len(anchors),-1) for p in pieces])
    return relative, template


def images(spectra):
    palette = matplotlib.colormaps["magma"]
    result = []
    for image in spectra:
        panel = Image.new("RGB",(224,224),"white")
        for row,channel in enumerate(image):
            rgb = palette(np.clip((channel[::-1]+12)/24,0,1),bytes=True)[...,:3]
            panel.paste(Image.fromarray(rgb).resize((224,73),Image.Resampling.BILINEAR),(0,74*row))
        result.append(panel)
    return result


def embeddings(args, all_anchors):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    pre = AutoImageProcessor.from_pretrained(MODEL_ID,revision=REVISION,use_fast=False,local_files_only=True)
    model = AutoModel.from_pretrained(MODEL_ID,revision=REVISION,local_files_only=True).eval().to(device)
    banks, timings = {}, {}
    for r, anchors in all_anchors.items():
        started = time.perf_counter()
        signal = np.load(args.data/f"signal_{r}.npy",mmap_mode="r")
        template, feats = [], []
        with torch.inference_mode():
            for start in range(0,len(anchors),16):
                spec, vec = vectorized_spectra(signal,anchors[start:start+16])
                inputs = pre(images=images(spec),return_tensors="pt").to(device)
                feature = model(**inputs).last_hidden_state[:,0].cpu().numpy()
                template.append(vec)
                feats.append(feature)
        banks[r] = (anchors, np.concatenate(template), np.concatenate(feats))
        timings[r] = time.perf_counter()-started
        print("DINO cache",r,len(anchors),round(timings[r],2),flush=True)
    return banks,dict(device=device,per_night_wall_s=timings,batch=16)


def join(bank,anchors,view):
    i = np.searchsorted(bank[0],anchors)
    assert np.array_equal(bank[0][i],anchors)
    if view=="spectral":
        return bank[1][i]
    return np.column_stack([bank[1][i],bank[2][i]])


def spread(n,anchors,confidence):
    i = np.arange(n)
    a = np.searchsorted(anchors,i)
    left,right = anchors[np.maximum(a-1,0)],anchors[np.minimum(a,len(anchors)-1)]
    use_right = (abs(right-i)<abs(left-i))
    j = np.where(use_right,np.minimum(a,len(anchors)-1),np.maximum(a-1,0))
    taper = np.clip(1-abs(anchors[j]-i)/5,0,1)
    return taper*(2*confidence[j]-1), taper>0


def self_check():
    d,s = spread(17,np.array([5,14]),np.array([.75,.25]))
    assert d[5]==.5 and d[14]==-.5 and d[0]==0 and s.sum()==16
    assert np.all(abs(d)<=.5)
    a = np.random.default_rng(42).normal(size=(12,13*250)).astype(np.float32)
    spec, vec = vectorized_spectra(a,np.array([6,7]))
    assert spec.shape[0]==vec.shape[0]==2 and np.isfinite(vec).all()
    assert len(images(spec))==2


def main():
    cli = arguments()
    args = cli.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    self_check()
    started = time.perf_counter()
    ys = labels(args.data)
    contrast = frozen(args.contrast,ys)
    dsp = {r:dsp_peaks(np.load(args.psd/f"psd_{r}.npy",mmap_mode="r")) for r in ys}
    train, evaluate, all_parts = {}, {}, {r:[] for r in ys}
    for f in CONFIG["folds"]:
        k = f["fold"]
        mask,seed,_ = samples(ys,f)
        train[k] = fit_anchors(dsp,mask,seed)
        evaluate[k] = {}
        for r in f["calibration"]+f["validation"]:
            base = find_peaks(contrast[k][r], height=.15, distance=5)[0]
            evaluate[k][r] = np.union1d(dsp[r],base[usable(base,len(ys[r]))])
        for r,a in (train[k]|evaluate[k]).items():
            all_parts[r].append(a)
    all_anchors = {r:np.unique(np.concatenate(parts)) for r,parts in all_parts.items()}
    print("Embeddings",sum(map(len,all_anchors.values())),flush=True)
    banks,timings = embeddings(args,all_anchors)
    results = {}
    for view in ("spectral","dino"):
        by_fold, candidate_folds = {}, []
        for f in CONFIG["folds"]:
            k = f["fold"]
            fit = train[k]
            X = np.concatenate([join(banks[r],a,view) for r,a in fit.items()])
            y = np.concatenate([ys[r][a] for r,a in fit.items()])
            model = make_pipeline(StandardScaler(),LogisticRegression(class_weight="balanced", C=.03,
                                                                 random_state=CONFIG["seed"]+k,max_iter=1000))
            model.fit(X,y)
            by_fold[k] = {}
            val_y, val_s, proposal_stats = [],[],[]
            for r,a in evaluate[k].items():
                confidence = model.predict_proba(join(banks[r],a,view))[:,1]
                delta,support = spread(len(ys[r]),a,confidence)
                base = np.clip(contrast[k][r],1e-6,1-1e-6)
                combined = expit(logit(base)+delta)
                by_fold[k][r] = combined
                if r not in f["validation"]:
                    continue
                positives = ys[r].astype(bool)
                true = intervals(positives)
                covered = sum(support[l:h].any() for l,h in true)
                val_y.extend(ys[r][a]);val_s.extend(confidence)
                proposal_stats.append(dict(record=r,candidates=len(a),positive_anchors=int(ys[r][a].sum()),
                     positive_seconds=int(positives.sum()),positive_seconds_in_support=int((positives&support).sum()),
                     support_seconds=int(support.sum()),events=len(true),events_in_support=int(covered)))
            candidate_folds.append(dict(fold=k,train_anchors=len(y),train_positive=int(y.sum()),
                    validation_anchor_AP=average_precision_score(val_y,val_s),
                    validation_anchor_ROC=roc_auc_score(val_y,val_s), nights=proposal_stats))
        params = dict(view=view,training="same detector-generated DSP anchors for both classifiers; fit seconds only",
                      training_absolute_max=CONFIG["max_fit_seconds"],peak_floor=.15,dsp_quantile=.94,
                      radius_s=4,logit_weight=1,estimator=dict(C=.03,class_weight="balanced"),
                      offline=True, window_seconds=12,model=MODEL_ID,revision=REVISION,
                      timings=timings,candidate_folds=candidate_folds,torch=torch.__version__,
                      transformers=transformers.__version__,runtime_s=time.perf_counter()-started)
        results[view] = validate_scores("candidates_"+view,by_fold,ys,args.output,params)["pooled"]
    baseline = validate_scores("frozen_contrast",contrast,ys,args.output,dict(frozen=True))
    assert abs(baseline["pooled"]["f1"]-.7558436701365081)<1e-12
    (args.output/"candidates_summary.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
