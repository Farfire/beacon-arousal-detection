"""Local matched-window pretrained pilots. No inference requests leave the machine."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from arousal_morphology import CONFIG, FS, calibrate, second_metrics

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.signal import stft
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DINOV2 = ("facebook/dinov2-small", "ed25f3a31f01632728cabb09d1542f84ab7b0056")
SMOLVLM = ("HuggingFaceTB/SmolVLM-256M-Instruct", "d039ab0d4b9311b617e8ffec1d06c8464364aeb3")
TIMESTRAL = ("mistralai/Timestral-5M", "bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f")


def windows(data, table):
    rng = np.random.default_rng(42)
    chosen, signal = [], []
    for r, group in table.groupby("record"):
        original = np.load(data/f"signal_{r}.npy", mmap_mode="r")
        targets = np.load(data/f"target_{r}.npy")
        options = group[group.clean_flanks & group.duration.between(4, 18)]
        options = options[options.apply(lambda e: all(
            6 <= a < len(targets)-6 and not targets[a-6:a].any()
            for a in (e.start,e.control)) and not targets[e.end:max(e.end,e.start+6)].any(), axis=1)]
        for idx in rng.choice(options.index.to_numpy(), min(16,len(options)), replace=False):
            e = options.loc[idx]
            for y, a in ((1,e.start),(0,e.control)):
                chosen.append((r,int(idx),a,y))
                signal.append(original[:, (a-6)*FS:(a+6)*FS].copy())
    return pd.DataFrame(chosen,columns=["record","pair","anchor","target"]), np.stack(signal)


def spectrum(signal):
    f,t,w = stft(signal[:, [1,7,10]],fs=FS,nperseg=500,noverlap=450,
                 detrend="constant",scaling="psd",boundary=None,padded=False)
    p = np.maximum(2*abs(w[:,:, (f>=1)&(f<=35)])**2,1e-12)
    db = 10*np.log10(p)
    ref = np.mean(db[...,t<4.5],axis=-1,keepdims=True)
    return db-ref, t


def spectrum_image(db, composite):
    if not composite:
        db = db[:1]
    strips = [Image.fromarray(matplotlib.colormaps["magma"](np.clip((ch[::-1]+12)/24,0,1),
                                                            bytes=True)[...,:3])
              for ch in db]
    result = Image.new("RGB",(224,224),"white")
    for image, top in zip(strips, np.arange(len(strips))*224//len(strips),strict=True):
        result.paste(image.resize((224,224//len(strips)-1),Image.Resampling.BILINEAR),(0,int(top)))
    return result


def waveform_image(signal):
    image = Image.new("RGB",(224,224),"white")
    draw = ImageDraw.Draw(image)
    idx = np.linspace(0,signal.shape[-1]-1,672,dtype=int)
    for k, (channel, limit) in enumerate(zip((1,7,10),(120,120,60),strict=True)):
        trace = np.clip(signal[channel,idx]/limit,-1,1)
        top = 37+74*k
        draw.line([(i/3,top-33*float(y)) for i,y in enumerate(trace)],
                  fill=(25,45,65),width=1)
    return image


def dino(db, raw):
    import torch
    from transformers import AutoImageProcessor, AutoModel
    processor = AutoImageProcessor.from_pretrained(*DINOV2[:1],revision=DINOV2[1],
                                                    use_fast=False,local_files_only=True)
    model = AutoModel.from_pretrained(DINOV2[0],revision=DINOV2[1],local_files_only=True).eval()
    results = {}
    for name, images in (("dino_spectra",[spectrum_image(d,True) for d in db]),
                         ("dino_waveform",[waveform_image(d) for d in raw])):
        feats = []
        started = perf_counter()
        with torch.inference_mode():
            for idx in range(0,len(images),8):
                x = processor(images=images[idx:idx+8],return_tensors="pt")
                feats.append(model(**x).last_hidden_state[:,0].numpy())
        results[name] = (np.concatenate(feats), (perf_counter()-started)/len(images), True)
    return results


def smolvlm(db):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    processor = AutoProcessor.from_pretrained(SMOLVLM[0],revision=SMOLVLM[1],
                                               use_fast=False,local_files_only=True)
    processor.image_processor.size = {"longest_edge": 512}
    processor.image_processor.do_image_splitting = False
    model = AutoModelForImageTextToText.from_pretrained(
        SMOLVLM[0],revision=SMOLVLM[1],local_files_only=True).eval()
    messages = [{"role":"user","content":[{"type":"image"},{"type":"text","text":
        "This is a sleep EEG spectrogram. Time runs left to right, low frequencies are "
        "at the bottom. Brighter pixels show more power than the recent baseline. "
        "Does an abrupt multi-frequency increase occur around the middle of the image? "
        "Answer with one letter A for yes or B for no."}]}]
    prompt = processor.apply_chat_template(messages,add_generation_prompt=True)
    ids = [processor.tokenizer.encode(letter,add_special_tokens=False) for letter in ("A","B")]
    assert all(len(i)==1 for i in ids) and ids[0] != ids[1]
    result = []
    start = perf_counter()
    with torch.inference_mode():
        for idx in range(0,len(db),4):
            images = [[spectrum_image(d,False)] for d in db[idx:idx+4]]
            batch = processor(text=[prompt]*len(images),images=images,padding=True,return_tensors="pt")
            assert batch.attention_mask[:,-1].bool().all()
            logits = model(**batch,logits_to_keep=1).logits
            binary = logits[:,0,[i[0] for i in ids]]
            result.extend(binary.softmax(-1)[:,0].tolist())
            if len(result) % 32 == 0:
                print(f"SmolVLM {len(result)}/{len(db)}",flush=True)
    return {"smolvlm_ab": (np.array(result), (perf_counter()-start)/len(db), False)}


def timestral(raw):
    from timestral import TimestralForecaster
    forecaster = TimestralForecaster.from_pretrained(
        TIMESTRAL[0],revision=TIMESTRAL[1],local_files_only=True)
    context = raw[..., :6*FS]
    truth = raw[..., 6*FS:10*FS]
    count = np.maximum(context.std(axis=-1),1e-3)
    residuals = []
    started = perf_counter()
    for a in range(0,len(raw),4):
        forecast = forecaster.forecast(context[a:a+4],prediction_length=truth.shape[-1])
        median = np.asarray(forecast.median)
        residuals.append(np.mean(abs(truth[a:a+4]-median)/count[a:a+4,:,None],axis=(1,2)))
    return {
        "timestral_raw": (np.concatenate(residuals), (perf_counter()-started)/len(raw), False),
        "persistence_raw": (np.mean(abs(truth-context[...,-1:])/count[...,None],axis=(1,2)), 0, False),
    }


def evaluate(name, frame, feature, predict_time, fit, output):
    ys = frame.target.to_numpy()
    folds, oof = [], []
    for fold in CONFIG["folds"]:
        keep = frame.record.isin(fold["fit"]).to_numpy()
        cal = frame.record.isin(fold["calibration"]).to_numpy()
        val = frame.record.isin(fold["validation"]).to_numpy()
        if fit:
            classifier = make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000,
                                               random_state=42+fold["fold"]))
            classifier.fit(feature[keep],ys[keep])
            probabilities = classifier.predict_proba(feature)[:,1]
        else:
            probabilities = feature
        cutoff = calibrate(ys[cal],probabilities[cal])
        selected = frame.loc[val].assign(score=probabilities[val],prediction=probabilities[val]>=cutoff)
        oof.append(selected)
        folds.append({**fold,"cutoff":cutoff,"auc":roc_auc_score(ys[val],probabilities[val]),
                      **second_metrics(ys[val],probabilities[val]>=cutoff)})
    out = pd.concat(oof)
    out.to_csv(output/f"{name}_window_predictions.csv",index=False)
    summary = dict(pooled=second_metrics(out.target,out.prediction),
                   fold_auc_mean=float(np.mean([f["auc"] for f in folds])),
                   pooled_auc=roc_auc_score(out.target,out.score),folds=folds,
                   inference_wall_s_per_window=predict_time)
    if name == "smolvlm_ab":
        summary["brier_ab_raw"] = brier_score_loss(out.target,out.score)
        summary["reliability"] = [{"n":len(g),"mean_p":float(g.score.mean()),
                                    "frequency":float(g.target.mean())}
                                   for _,g in out.groupby(pd.cut(out.score,np.linspace(0,1,6),
                                                                include_lowest=True),observed=True)]
    print(name,summary["pooled"],flush=True)
    return summary


def main():
    import torch
    import transformers
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("pilot",choices=["dino","smolvlm","timestral"])
    args = parser.parse_args()
    frame, raw = windows(args.data,pd.read_csv(args.output/"matched_windows.csv"))
    db,t = spectrum(raw)
    def write(results):
        out = {name:evaluate(name,frame,*values,args.output) for name,values in results.items()}
        out.update(windows=len(frame), torch=torch.__version__,transformers=transformers.__version__,
                   model={"dino":DINOV2,"smolvlm":SMOLVLM,"timestral":TIMESTRAL}[args.pilot])
        (args.output/f"pilot_{args.pilot}.json").write_text(json.dumps(out,indent=2)+"\n")
    if args.pilot == "timestral":
        write(timestral(raw))
    elif args.pilot == "smolvlm":
        write(smolvlm(db))
    else:
        results = dino(db,raw)
        residual = np.sqrt(np.mean(db[..., (t>=6)&(t<10)].mean(-1)**2,axis=(1,2)))
        write({**results,"spectral_distance":(residual,0,False)})


if __name__ == "__main__":
    main()
