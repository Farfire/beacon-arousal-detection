"""Local-only paired signal figures and matched-control spectral diagnostics."""
import argparse
import json
from pathlib import Path

from arousal_morphology import (
    BANDS, CONFIG, FS, MODELS, audit_frames, band_power, intervals, normalize,
    power_per_second,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.fft import rfftfreq
from scipy.signal import stft
from sklearn.metrics import roc_auc_score

CHANNELS_SHOWN = (1, 7, 10)
METHOD_LABELS = ("Puissance brute", "Fond local centré", "Fond passé", "Médiane de nuit")
BLEU = "#176b99"
ORANGE = "#b34c13"


def make_windows(ys, frame, hyp, seed=42):
    rng = np.random.default_rng(seed)
    windows = []
    for r, mask in ys.items():
        pred = frame[frame.record == r].prediction.to_numpy()
        h = hyp[hyp.record == r]
        seconds = np.arange(len(mask))
        stage = h.stage.to_numpy()[np.searchsorted(h.start_s, seconds, side="right")-1]
        negative = np.r_[0, mask.cumsum()]
        for a, b in intervals(mask):
            d = b-a
            if a-d < 0 or b+d > len(mask):
                continue
            candidates = np.arange(d, len(mask)-2*d+1)
            clean = negative[candidates+2*d] == negative[candidates-d]
            candidates = candidates[clean & (stage[candidates+d//2] == stage[a+d//2])]
            if not len(candidates):
                continue
            nearby = candidates[abs(candidates-a) <= 3600]
            control = int(rng.choice(nearby if len(nearby) else candidates))
            windows.append(dict(record=r, start=int(a), end=int(b), duration=int(d),
                                control=control, stage=int(stage[a+d//2]),
                                coverage=float(pred[a:b].mean()), control_pred=float(
                                pred[control:control+d].mean()),
                                clean_flanks=bool(not (mask[a-d:a].any() or mask[b:b+d].any()))))
    return windows


def spectral_diagnostics(windows, models, raw_rms, names, output):
    rows = []
    for method, by_record in models.items():
        event_levels, control_levels, nights, records = [], [], [], []
        for event in windows:
            if not event["clean_flanks"]:
                continue
            r, a, c, d = (event[k] for k in ("record", "start", "control", "duration"))
            features = by_record[r]
            response = np.stack([[features[s-d:s].mean(0), features[s:s+d].mean(0),
                                  features[s+d:s+2*d].mean(0)] for s in (a, c)])
            event_levels.append(response[0])
            control_levels.append(response[1])
            nights.append(r)
            if method == "absolute":
                rms = raw_rms[r]
                changes = [rms[s:s+d].mean(0)-rms[s-d:s].mean(0) for s in (a, c)]
                records.append(changes)
        event_levels, control_levels, nights = map(np.array, (event_levels, control_levels, nights))
        event_delta = event_levels[:, 1]-event_levels[:, 0]
        control_delta = control_levels[:, 1]-control_levels[:, 0]
        if method == "absolute":
            pair = np.array(records)
            channels = [
                dict(channel=ch, event_raw=float((abs(pair[:,0,i]) >= 3).mean()),
                     control_raw=float((abs(pair[:,1,i]) >= 3).mean()),
                     event_band=float((abs(event_delta[:,i]) >= 3).any(1).mean()),
                     control_band=float((abs(control_delta[:,i]) >= 3).any(1).mean()))
                for i, ch in enumerate(names)]
            for i, ch in enumerate(names):
                for j, (low, high) in enumerate(BANDS):
                    contrast = event_delta[:,i,j]-control_delta[:,i,j]
                    rows.append(dict(channel=ch, band=f"{low}–{high}",
                        event_before=float(np.median(event_levels[:,0,i,j])),
                        event_delta=float(np.median(event_delta[:,i,j])),
                        event_after_delta=float(np.median(event_levels[:,2,i,j]-event_levels[:,0,i,j])),
                        control_delta=float(np.median(control_delta[:,i,j])),
                        paired_delta=float(np.median(contrast)),
                        night_positive=sum(np.median(contrast[nights == r]) > 0 for r in np.unique(nights)),
                        night_negative=sum(np.median(contrast[nights == r]) < 0 for r in np.unique(nights))))
        target = np.r_[np.ones(len(nights)), np.zeros(len(nights))]
        # Unsigned shift of the entire band vector, scaled by dimension count.
        rms_shift = np.sqrt(np.mean(np.concatenate([event_delta, control_delta])**2, axis=(1, 2)))
        # Power levels in the centre, which retain absolute intensity only for the raw input.
        center = np.concatenate([event_levels[:, 1], control_levels[:, 1]])
        energy = np.sqrt(np.mean((center if method != "absolute" else
                                  center-np.median(center, axis=0))**2, axis=(1, 2)))
        shift_evt, shift_ctrl = np.split(rms_shift, 2)
        yield method, dict(pairs=len(nights), median_shift_event_db=float(np.median(shift_evt)),
                           median_shift_control_db=float(np.median(shift_ctrl)),
                           pre_to_during_auc=roc_auc_score(target, rms_shift),
                           center_energy_auc=roc_auc_score(target, energy),
                           contribution_event_by_band=np.mean(event_delta**2, axis=(0, 1)).tolist(),
                           contribution_control_by_band=np.mean(control_delta**2, axis=(0, 1)).tolist())
    pd.DataFrame(rows).to_csv(output/"channel_bands.csv", index=False)
    pd.DataFrame(channels).to_csv(output/"channel_reactions.csv", index=False)


def select_examples(windows):
    selection = []
    categories = [lambda e: e["coverage"] >= .8, lambda e: 0 < e["coverage"] < .8,
                  lambda e: e["coverage"] == 0, lambda e: True]
    eligible = [e for e in windows if e["clean_flanks"] and 5 <= e["duration"] <= 30]
    for condition, preferred_length in zip(categories, ([5, 8, 12, 16], [5, 8, 12, 16],
                                                         [5, 7, 9, 12], [5, 7, 9, 12])):
        group = []
        for d in preferred_length:
            options = [e for e in eligible if condition(e) and
                       e["record"] not in {v["record"] for v in group}]
            if condition is categories[-1]:
                # Show both correctly quiet controls and false-positive mimics when available.
                preferred = [e for e in options if (e["control_pred"] > 0) == (len(group) >= 2)]
                options = preferred or options
            group.append(min(options, key=lambda e: (abs(e["duration"]-d), e["record"], e["start"])))
        selection.append(group)
    return selection


def stft_db(samples, start, stop):
    left = max(0, start-34)
    right = min(samples.shape[-1]//FS, stop+20)
    source = samples[:, left*FS:right*FS]
    freq, time, s = stft(source, fs=FS, nperseg=500, noverlap=438,
                        detrend="constant", scaling="psd", boundary=None, padded=False)
    keep = (freq >= 1) & (freq <= 35)
    p = 10*np.log10(np.maximum(2*abs(s[:, keep])**2, 1e-12))
    return freq[keep], time+left, p


def night_frequency_background(psds):
    # Use the same 2-second STFT as the plotted panels.
    freq, _, p = stft(psds[:, :], fs=FS, nperseg=500, noverlap=0, detrend="constant",
                     scaling="psd", boundary=None, padded=False)
    keep = (freq >= 1) & (freq <= 35)
    return np.median(10*np.log10(np.maximum(2*abs(p[:, keep])**2, 1e-12)), axis=-1)


def relative_spectra(t, p, night):
    def means(left, right):
        start, stop = np.searchsorted(t,left), np.searchsorted(t,right)
        cs = np.concatenate([np.zeros_like(p[..., :1], dtype=float),
                              np.cumsum(p, axis=-1, dtype=float)], axis=-1)
        return cs[...,stop]-cs[...,start], stop-start
    past, past_n = means(t-33, t-3)
    left, left_n = means(t-18,t-3)
    right, right_n = means(t+3,t+18)
    centered = (left+right)/np.maximum(left_n+right_n, 1)
    return (p, p-centered, p-past/np.maximum(past_n, 1), p-night[..., None])


def mark(ax, event, pred, start, stop, is_control):
    mid = event["control"] if is_control else event["start"]
    d = event["duration"]
    if not is_control:
        ax.axvspan(0, d, color=BLEU, alpha=.12)
        for x in (0, d):
            ax.axvline(x, color=BLEU, lw=1.15)
    for a, b in intervals(pred[start:stop]):
        for x in (start+a-mid, start+b-mid):
            ax.axvline(x, color=ORANGE, lw=1, ls="--")
    ax.set_xlim(start-mid, stop-mid)


def figures(frame, samples, names, selections, durations, output):
    all_frames = []
    for index, group in enumerate(selections):
        control = index == 3
        for e in group:
            r, d = e["record"], e["duration"]
            mid = e["control"] if control else e["start"]
            f, t, p = stft_db(samples[r], mid-d, mid+2*d)
            all_frames.append((f, t, p))
    visible = np.concatenate([s[2] for s in all_frames], axis=-1)
    spectral_limits = np.quantile(visible, [.03, .97], axis=(1, 2)).T
    amp_limits = np.zeros(12)
    for c in CHANNELS_SHOWN:
        amp_limits[c] = np.ceil(np.quantile(np.concatenate([
            abs(samples[e["record"]][c, (e["start"]-e["duration"])*FS:
                                      (e["end"]+e["duration"])*FS])
            for group in selections[:3] for e in group]), .99)/10)*10
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(9, 3.7), layout="constrained")
    ax.hist(durations, bins=np.arange(1, max(durations)+3, 2), color=BLEU)
    ax.axvline(np.median(durations), color=ORANGE, ls="--", label=f"Médiane {np.median(durations):.0f} s")
    ax.set(xlabel="Durée annotée (s)", ylabel="Nombre d’événements",
           title="Durée des micro-éveils annotés · 10 nuits Beacon")
    ax.legend(frameon=False)
    fig.savefig(output/"durees.png", dpi=140)
    plt.close(fig)
    titles = ["Micro-éveils bien couverts", "Micro-éveils partiellement détectés",
              "Micro-éveils ratés", "Fenêtres témoins sans micro-éveil"]
    files = ["bien-detectes", "partiels", "rates", "temoins"]
    for idx, group in enumerate(selections):
        control = idx == 3
        fig, axes = plt.subplots(6, 4, figsize=(16, 11), sharex="col", layout="constrained")
        fig.suptitle(titles[idx]+" · Beacon, signaux réels à 250 Hz", fontsize=19, x=.03, ha="left")
        for col, e in enumerate(group):
            r, d = e["record"], e["duration"]
            mid = e["control"] if control else e["start"]
            a, b = mid-d, mid+2*d
            pred = frame[frame.record == r].prediction.to_numpy()
            f,t,p = all_frames[idx*4+col]
            visible = (t >= a) & (t <= b)
            axes[0,col].set_title(f"Nuit {r} · {d} s · "+f'{(e["control_pred"] if control else e["coverage"]):.0%} prédit')
            for j,c in enumerate(CHANNELS_SHOWN):
                raw, spec = axes[2*j:2*j+2,col]
                raw.plot(np.arange(-d*FS,2*d*FS)/FS, samples[r][c,a*FS:b*FS],
                         lw=.5, color="#253044")
                raw.set(ylim=(-amp_limits[c], amp_limits[c]))
                lo, hi = spectral_limits[c]
                spec.pcolormesh(t[visible]-mid, f, p[c][:,visible], shading="auto", cmap="magma", vmin=lo, vmax=hi)
                spec.set(ylim=(1,35), yticks=[4,12,24,35])
                if col == 0:
                    raw.set_ylabel(f"{names[c]} (µV)")
                    spec.set_ylabel("Fréquence (Hz)")
                for panel in (raw,spec):
                    mark(panel,e,pred,a,b,control)
            axes[-1,col].set_xlabel("Temps relatif (s)")
        fig.supxlabel("Bleu plein = annotation   ·   Orange pointillé = frontières prédites   ·   Échelles communes par canal")
        fig.savefig(output/(files[idx]+".png"), dpi=138)
        plt.close(fig)

    picked = [selections[i][0] for i in (0, 1, 2)] + [selections[3][-1]]
    fig, axes = plt.subplots(4,4,figsize=(15,10),sharey=True,layout="constrained")
    fig.suptitle("Avant / après · canal C4_M1 · données Beacon réelles", fontsize=19, x=.03, ha="left")
    for row, e in enumerate(picked):
        r, d = e["record"], e["duration"]
        mid = e["control"] if row == 3 else e["start"]
        a,b = mid-d,mid+2*d
        pred = frame[frame.record == r].prediction.to_numpy()
        f,t,p = stft_db(samples[r][1:2],a,b)
        reference = night_frequency_background(samples[r][1:2])
        visible = (t>=a)&(t<=b)
        for col, (panel, power) in enumerate(zip(axes[row],relative_spectra(t,p,reference),strict=True)):
            lo,hi = spectral_limits[1] if col == 0 else (-12,12)
            im = panel.pcolormesh(t[visible]-mid,f,power[0][:,visible],cmap="magma" if col == 0 else
                                  "RdBu_r",vmin=lo,vmax=hi,shading="auto")
            mark(panel,e,pred,a,b,row == 3)
            panel.set_ylim(1,35)
            if row == 0:
                panel.set_title(METHOD_LABELS[col])
            if col == 0:
                panel.set_ylabel(f"{['Détecté','Partiel','Raté','Témoin'][row]}\nFréquence (Hz)")
            if row == 3:
                panel.set_xlabel("Temps relatif (s)")
                if col in (0,3):
                    fig.colorbar(im,ax=axes[:,0] if col == 0 else axes[:,1:], shrink=.56,
                                 label="dB re 1 µV²/Hz" if col == 0 else "Écart au fond (dB)")
    fig.savefig(output/"avant-apres.png",dpi=145)
    plt.close(fig)


def band_figure(output):
    data = pd.read_csv(output/"channel_bands.csv")
    matrix = data.pivot(index="channel",columns="band",values="paired_delta")
    bands = [f"{lo}–{hi}" for lo,hi in BANDS]
    channels = data.channel.drop_duplicates()
    matrix = matrix.loc[channels,bands]
    fig, ax = plt.subplots(figsize=(8.6,6), layout="constrained")
    im = ax.imshow(matrix,cmap="RdBu_r",vmin=-6.25,vmax=6.25,aspect="auto")
    ax.set(xticks=np.arange(len(bands)),xticklabels=bands,yticks=np.arange(len(channels)),
           yticklabels=channels,xlabel="Bande de fréquences (Hz)",ylabel="Canal",
           title="Comment la puissance change pendant un micro-éveil")
    for i,row in enumerate(matrix.to_numpy()):
        for j,value in enumerate(row):
            ax.text(j,i,f"{value:+.1f}",ha="center",va="center",
                    color="white" if abs(value)>4.5 else "#20252e",fontsize=9)
    fig.colorbar(im,ax=ax,label="Changement vs avant, corrigé du témoin (dB)",shrink=.83)
    fig.supxlabel("Médiane de 858 paires · témoins appariés sur la nuit, la durée et le stade au milieu",
                  fontsize=9)
    fig.savefig(output/"bandes.png",dpi=150)
    plt.close(fig)


def event_groups(windows):
    table = pd.DataFrame(windows)
    bins = pd.cut(table.duration,[0,5,10,15,24],labels=["1–5","6–10","11–15","16–23"])
    def stats(group):
        return dict(n=len(group),missed=int((group.coverage==0).sum()),
                    partial=int(((group.coverage>0)&(group.coverage<.8)).sum()),
                    mostly=int((group.coverage>=.8).sum()))
    return dict(duration={str(k):stats(g) for k,g in table.groupby(bins,observed=True)},
                stage={str(k):stats(g) for k,g in table.groupby("stage")})


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--data",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--prediction",type=Path,required=True)
    cli.add_argument("--historical",nargs="*",type=Path,default=[])
    cli.add_argument("--check-only",action="store_true")
    args=cli.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    ys = {r: np.load(args.data/f"target_{r}.npy").astype(bool) for r in range(10)}
    frames = {}
    for path in [args.prediction,*args.historical]:
        frame = pd.read_csv(path).sort_values(["record","second"])
        frames[path.stem] = audit_frames(frame,ys,CONFIG)
    frame = pd.read_csv(args.prediction).sort_values(["record","second"])
    hyp = pd.read_csv(args.data/"hypnograms.csv")
    names = pd.read_csv(args.data/"channels.csv").name.tolist()
    source = pd.read_csv(args.data/"events_train.csv")
    raw_durations = (source.stop_s-source.start_s).to_numpy()
    durations = np.concatenate([np.diff(intervals(y),axis=1)[:,0] for y in ys.values()])
    windows = make_windows(ys,frame,hyp)
    selections = select_examples(windows)
    samples, band_models = {}, {k:{} for k in MODELS}
    raw_rms = {}
    for r in ys:
        psd = power_per_second(args.data,r,args.output)
        bands = band_power(psd, rfftfreq(FS,1/FS))
        for method in MODELS:
            band_models[method][r] = normalize(bands,method)
        samples[r] = np.load(args.data/f"signal_{r}.npy",mmap_mode="r")
        rms_chunks = []
        for start in range(0,len(ys[r]),1024):
            b = samples[r][:,start*FS:(start+1024)*FS].reshape(12,-1,FS)
            rms_chunks.append(10*np.log10(np.maximum(b.var(axis=2),1e-12)).T)
        raw_rms[r] = np.concatenate(rms_chunks)
    stats = dict(durations={key: dict(count=len(d), mean=float(d.mean()),
                                      p05=float(np.quantile(d,.05)), median=float(np.median(d)),
                                      p95=float(np.quantile(d,.95)), maximum=int(d.max()))
                            for key,d in (("events_csv",raw_durations),("targets_contiguous",durations))},
                 prediction=args.prediction.stem, historical=frames, selected=selections,
                 event_breakdown=event_groups(windows),
                 spectral=dict(spectral_diagnostics(windows,band_models,raw_rms,names,args.output)))
    (args.output/"morphology.json").write_text(json.dumps(stats,indent=2)+"\n")
    pd.DataFrame(windows).to_csv(args.output/"matched_windows.csv",index=False)
    if not args.check_only:
        figures(frame,samples,names,selections,raw_durations,args.output)
        band_figure(args.output)


if __name__ == "__main__":
    main()
