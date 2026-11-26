"""Matched nightly validation of spectral backgrounds and change heuristics."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "2"

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.fft import rfft, rfftfreq
from sklearn.ensemble import HistGradientBoostingClassifier

from beacon.evaluation import CONFIG, calibrate

FS = 250
BANDS = ((1, 4), (4, 8), (8, 12), (12, 16), (16, 25), (25, 35))
MODELS = ("absolute", "centered30", "past30", "night_median")
HGB = dict(max_iter=100, learning_rate=0.1, max_leaf_nodes=15,
           l2_regularization=1.0, early_stopping=False)


def intervals(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges.reshape(-1, 2)


def second_metrics(y, pred):
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    tp = int((y & pred).sum())
    fp = int((~y & pred).sum())
    fn = int((y & ~pred).sum())
    tn = len(y) - tp - fp - fn
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                f1=2*tp/max(1, 2*tp+fp+fn), precision=tp/max(1, tp+fp),
                recall=tp/max(1, tp+fn), accuracy=(tp+tn)/len(y))


def event_metrics(y, pred):
    """One-to-one matching by largest intersection-over-union (minimum 0.1)."""
    true, alerts = intervals(y), intervals(pred)
    candidates = []
    overlap_count = np.zeros(len(true), dtype=int)
    for i, (a, b) in enumerate(true):
        for j in range(np.searchsorted(alerts[:, 1], a, side="right"),
                       np.searchsorted(alerts[:, 0], b)):
            c, d = alerts[j]
            overlap_count[i] += min(b, d) - max(a, c)
            iou = (min(b, d)-max(a, c))/(max(b, d)-min(a, c))
            if iou >= 0.1:
                candidates.append((-iou, i, j))
    used_true, used_alerts, starts, stops, first_hits = set(), set(), [], [], []
    for _, i, j in sorted(candidates):
        if i in used_true or j in used_alerts:
            continue
        a, b = true[i]
        c, d = alerts[j]
        used_true.add(i)
        used_alerts.add(j)
        starts.append(int(c-a))
        stops.append(int(d-b))
        first_hits.append(int(max(c-a, 0)))
    coverage = overlap_count / np.maximum(1, true[:, 1]-true[:, 0])
    missed = overlap_count == 0
    scores = second_metrics(y, pred)
    return dict(events=len(true), alerts=len(alerts), matched=len(used_true),
                false_alerts=len(alerts)-len(used_alerts), missed_any=int(missed.sum()),
                missed_seconds=int((true[missed, 1]-true[missed, 0]).sum()),
                partial=int(((coverage > 0) & (coverage < 0.8)).sum()),
                mostly=int((coverage >= 0.8).sum()),
                unmatched_truth=len(true)-len(used_true),
                false_seconds_inside_matched_alerts=int(sum(
                    (~np.asarray(y, bool)[slice(*alerts[j])]).sum() for j in used_alerts)),
                false_seconds_outside_matched_alerts=int(scores["fp"]-sum(
                    (~np.asarray(y, bool)[slice(*alerts[j])]).sum() for j in used_alerts)),
                start_errors=starts, stop_errors=stops, first_hits=first_hits)


def summarize_events(per_night, seconds):
    summed = {key: sum(n[key] for n in per_night) for key in
              ("events", "alerts", "matched", "false_alerts", "missed_any", "missed_seconds",
               "partial", "mostly", "unmatched_truth", "false_seconds_inside_matched_alerts",
               "false_seconds_outside_matched_alerts")}
    summed["false_alerts_per_hour"] = summed["false_alerts"]*3600/seconds
    summed["event_precision"] = summed["matched"]/max(1, summed["alerts"])
    summed["event_recall"] = summed["matched"]/max(1, summed["events"])
    for field in ("start_errors", "stop_errors", "first_hits"):
        values = np.concatenate([n[field] for n in per_night])
        summed[field] = (dict(signed_median=float(np.median(values)),
                              absolute_median=float(np.median(abs(values))),
                              p90_absolute=float(np.quantile(abs(values), 0.9)))
                         if len(values) else None)
    return summed


def power_per_second(data, record, cache):
    path = cache/f"psd_{record}.npy"
    if not path.exists():
        samples = np.load(data/f"signal_{record}.npy", mmap_mode="r")
        n = samples.shape[-1]//FS
        window = np.hanning(FS).astype(np.float32)
        chunks = []
        for start in range(0, n, 1024):
            block = samples[:, start*FS:min(n, start+1024)*FS].reshape(12, -1, FS)
            centered = (block-block.mean(axis=-1, keepdims=True))*window
            power = abs(rfft(centered, workers=2))**2*(2/(FS*(window**2).sum()))
            chunks.append(power.transpose(1, 0, 2))
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, np.concatenate(chunks))
        tmp.replace(path)
    return np.load(path, mmap_mode="r")


def band_power(psd, freq):
    return np.stack([10*np.log10(np.maximum(psd[..., (freq >= a) & (freq < b)].sum(axis=-1)
                                           * (freq[1]-freq[0]), 1e-12))
                     for a, b in BANDS], axis=-1).astype(np.float32)


def ranges(arr, start, stop):
    """Clipped mean, substituting the first available frame at recording edges."""
    n = len(arr)
    start = np.clip(start, 0, n-1)
    stop = np.clip(stop, start+1, n)
    cs = np.concatenate([np.zeros_like(arr[:1], dtype=np.float64),
                         np.cumsum(arr, axis=0, dtype=np.float64)])
    return ((cs[stop]-cs[start])/(stop-start).reshape(
        (-1,)+(1,)*(arr.ndim-1))).astype(np.float32)


def normalize(db, method):
    i = np.arange(len(db))
    if method == "absolute":
        return db
    if method == "past30":
        result = db-ranges(db, i-32, i-2)
        result[:3] = 0
        return result
    if method == "night_median":
        return db-np.median(db, axis=0)
    before = ranges(db, i-17, i-2)
    after = ranges(db, i+3, i+18)
    left = np.clip(i-2, 0, 15)[:, None, None]
    right = np.clip(len(db)-i-3, 0, 15)[:, None, None]
    return db-(before*left+after*right)/(left+right)


def features(bands, stages, method, channels):
    band = normalize(bands[:, channels], method)
    return np.column_stack((band.reshape(len(band), -1), stages)).astype(np.float32)


def spectral_peaks(psd, count):
    local = (psd[..., 1:-1] > psd[..., :-2]) & (psd[..., 1:-1] >= psd[..., 2:])
    ranked = np.argpartition(np.where(local, psd[..., 1:-1], -1), -count, axis=-1)[..., -count:]
    valid = np.take_along_axis(local, ranked, axis=-1)
    return np.where(valid, ranked+1, -1000)


def peak_score(psd, history, count):
    i = np.arange(len(psd))
    if history == "short":
        ref = ranges(psd, i-12, i-2)
    elif history == "hour":
        ref = ranges(psd, i-3602, i-2)
    else:
        ref = ranges(psd, i*0, np.minimum(i-2, 300))
    rolling = spectral_peaks(ranges(psd, i-2, i+1), count)
    known = spectral_peaks(ref, count)
    distance = abs(rolling[..., :, None]-known[..., None, :])
    distance = np.where(known[..., None, :] >= 0, distance, 0)
    distances = np.where(rolling >= 0, distance.min(axis=-1), 0)
    rank = 0 if count == 1 else -2
    changed = np.sort(np.minimum(distances, 8), axis=-1)[..., rank]
    score = np.partition(changed, -2, axis=1)[:, -2].astype(np.float32)
    score[:3] = 0
    return score


def edge_score(db, width, channel_votes=2, band_votes=2, slack=0):
    i = np.arange(len(db))
    before = ranges(db, i-width, i)
    after = ranges(db, i, i+width)
    shifts = abs(after-before)
    channel_scores = np.partition(shifts, -band_votes, axis=2)[:, :, -band_votes]
    if slack:
        channel_scores = np.maximum.reduce([channel_scores,
            np.r_[channel_scores[:1], channel_scores[:-1]],
            np.r_[channel_scores[1:], channel_scores[-1:]]])
    score = np.partition(channel_scores, -channel_votes, axis=1)[:, -channel_votes]
    score[:width], score[-width+1 if width > 1 else len(score):] = 0, 0
    return score, before, after


def paired_score(db, reverse=False):
    if reverse:
        return paired_score(db[::-1])[::-1]
    edge, before, after = edge_score(db, 2)
    local = np.r_[False, (edge[1:-1] > edge[:-2]) & (edge[1:-1] >= edge[2:]), False]
    ends = np.flatnonzero(local)
    result = np.zeros(len(db), dtype=np.float32)
    for end in ends:
        starts = ends[np.searchsorted(ends, end-30):np.searchsorted(ends, end-2)]
        if len(starts) == 0:
            continue
        return_distance = np.mean(abs(before[starts]-after[end]), axis=(1, 2))
        departure = np.mean(abs(after[starts]-before[starts]), axis=(1, 2))
        similarity = np.maximum(0, 1-return_distance/np.maximum(departure, 1e-6))
        scores = np.minimum(edge[starts], edge[end])*similarity
        index = scores.argmax()
        segment = slice(starts[index], end)
        result[segment] = np.maximum(result[segment], scores[index])
    return result


def audit_frames(frame, ys, protocol):
    folds = {r: fold["fold"] for fold in protocol["folds"] for r in fold["validation"]}
    assert set(frame.record) == set(ys) and not frame.duplicated(["record", "second"]).any()
    events, per_night = [], {}
    for r, group in frame.groupby("record"):
        assert np.array_equal(group.second, np.arange(len(ys[r])))
        assert np.array_equal(group.target, ys[r])
        assert (group.fold == folds[r]).all() and group.prediction.isin([0, 1]).all()
        stats = event_metrics(ys[r], group.prediction)
        events.append(stats)
        per_night[str(r)] = {**second_metrics(ys[r], group.prediction),
                            **summarize_events([stats], len(group))}
    return dict(pooled={**second_metrics(frame.target, frame.prediction),
                        **summarize_events(events, len(frame))}, per_night=per_night,
                fold_scores=[dict(fold=int(k), **second_metrics(g.target, g.prediction))
                             for k, g in frame.groupby("fold")])


def evaluate(name, ys, output, matrices=None, scores=None, params=None, smooth_trailing=1):
    started = perf_counter()
    frames, details = [], []
    for fold in CONFIG["folds"]:
        seed = CONFIG["seed"]+fold["fold"]
        fit_count = 0
        predict_seconds = 0
        if matrices is not None:
            yfit = np.concatenate([ys[r] for r in fold["fit"]])
            sample = np.random.default_rng(seed).choice(len(yfit), CONFIG["max_fit_seconds"], replace=False)
            matrix = np.concatenate([matrices[r] for r in fold["fit"]])
            estimator = HistGradientBoostingClassifier(random_state=seed, **HGB)
            estimator.fit(matrix[sample], yfit[sample])
            fit_count = len(sample)
            tick = perf_counter()
            computed = {r: estimator.predict_proba(matrices[r])[:, 1]
                        for r in fold["calibration"]+fold["validation"]}
            if smooth_trailing > 1:
                computed = {r: ranges(v, np.arange(len(v))-smooth_trailing+1,
                                      np.arange(len(v))+1) for r, v in computed.items()}
            predict_seconds = perf_counter()-tick
        else:
            computed = scores
        cal_y = np.concatenate([ys[r] for r in fold["calibration"]])
        cal_s = np.concatenate([computed[r] for r in fold["calibration"]])
        cutoff = calibrate(cal_y, cal_s)
        details.append({**fold, "seed": seed, "cutoff": cutoff, "fit_seconds": fit_count,
                        "predict_wall_seconds": predict_seconds,
                        "calibration": second_metrics(cal_y, cal_s >= cutoff)})
        for r in fold["validation"]:
            s = computed[r]
            frames.append(pd.DataFrame(dict(record=r, second=np.arange(len(s)), fold=fold["fold"],
                                            target=ys[r], score=s, prediction=(s >= cutoff).astype(int),
                                            threshold=cutoff)))
    frame = pd.concat(frames).sort_values(["record", "second"])
    result = audit_frames(frame, ys, CONFIG)
    result.update(method=name, params=params, folds=details, elapsed_s=perf_counter()-started)
    frame.to_csv(output/f"{name}_predictions.csv", index=False)
    (output/f"{name}.json").write_text(json.dumps(result, indent=2)+"\n")
    print(name, f'F1={result["pooled"]["f1"]:.5f}', flush=True)
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--references", nargs="*", type=Path, default=[])
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    ys, bands, stages, peak_scores = {}, {}, {}, {}
    hyp = pd.read_csv(args.data/"hypnograms.csv")
    targets = pd.read_csv(args.data/"targets_train.csv")
    events = pd.read_csv(args.data/"events_train.csv")
    psd_elapsed = {}
    for r in range(10):
        tick = perf_counter()
        ys[r] = np.load(args.data/f"target_{r}.npy").astype(bool)
        t = targets[targets.record == r]
        assert np.array_equal(t.second, np.arange(len(ys[r])))
        assert np.array_equal(t.target, ys[r]) and np.array_equal(t.identifier, r*100000+t.second)
        raster = np.zeros_like(ys[r])
        for a, b in events.loc[events.record == r, ["start_s", "stop_s"]].itertuples(index=False):
            raster[a:b] = True
        assert np.array_equal(raster, ys[r])
        psd = power_per_second(args.data, r, args.output)
        bands[r] = band_power(psd, rfftfreq(FS, 1/FS))
        h = hyp[hyp.record == r]
        s = h.stage.to_numpy()[np.searchsorted(h.start_s, np.arange(len(ys[r])), side="right")-1]
        stages[r] = (s[:, None] == np.arange(-1, 5))
        psd_elapsed[r] = perf_counter()-tick
        for history in ("short", "hour", "start"):
            for count in (1, 5):
                key = f"peak{count}_{history}"
                start = perf_counter()
                score = peak_score(psd[:, :8, 1:36], history, count)
                peak_scores.setdefault(key, {})[r] = (score, perf_counter()-start)
        print(f"Prepared night {r}", flush=True)

    summary_path = args.output/"summary.json"
    summary = dict(protocol=CONFIG, protocol_sha256=hashlib.sha256(
                   (Path(__file__).resolve().parents[1]/"configs/cv.json").read_bytes()).hexdigest(),
                   versions=dict(numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                                 sklearn=sklearn.__version__), threads=2, bands_hz=BANDS,
                   stft_seconds=1, psd_band_wall_seconds=psd_elapsed, runs={}, references={})
    def save():
        summary_path.write_text(json.dumps(summary, indent=2)+"\n")

    def run(name, **kwargs):
        result = evaluate(name, ys, args.output, **kwargs)
        summary["runs"][name] = result
        save()
        return result

    for path in args.references:
        frame = pd.read_csv(path).sort_values(["record", "second"])
        summary["references"][path.name] = audit_frames(frame, ys, CONFIG)
    save()
    for method in MODELS:
        run(method, matrices={r: features(bands[r], stages[r], method, list(range(12))) for r in ys},
            params=dict(background=method, estimator=HGB, channels=list(range(12)), stage=True))
    # Use the prespecified strongest real-time candidate for all leave-one-out comparisons.
    for skipped in [*range(12), "eeg_only", "without_eeg"]:
        keep = ([c for c in range(12) if c != skipped] if isinstance(skipped, int)
                else list(range(8)) if skipped == "eeg_only" else list(range(8, 12)))
        run(f"past30_channels_{skipped}",
            matrices={r: features(bands[r], stages[r], "past30", keep) for r in ys},
            params=dict(background="past30", estimator=HGB, channels=keep, stage=True))
    edge_candidates = [(w, 2, 2, 0) for w in (1, 2, 4)] + [(2, 1, 1, 0), (2, 4, 2, 0), (2, 2, 2, 1)]
    for width, channels, nbands, slack in edge_candidates:
        start = perf_counter()
        scores = {r: edge_score(bands[r], width, channels, nbands, slack)[0] for r in ys}
        run(f"edge_{width}s_{channels}c_{nbands}b_slack{slack}", scores=scores,
            params=dict(width_s=width, channel_votes=channels, band_votes=nbands, slack_s=slack,
                        feature_wall_seconds=perf_counter()-start))
    for mode in ("forward", "reverse", "both"):
        start = perf_counter()
        scores = {}
        for r in ys:
            if mode == "both":
                scores[r] = np.sqrt(paired_score(bands[r])*paired_score(bands[r], reverse=True))
            else:
                scores[r] = paired_score(bands[r], reverse=mode == "reverse")
        run(f"paired_{mode}", scores=scores, params=dict(duration_s=[3, 30], direction=mode,
                 feature_wall_seconds=perf_counter()-start))
    for name, records in peak_scores.items():
        run(name, scores={r: records[r][0] for r in ys}, params=dict(
            reference=name.split("_")[1], changed_peaks=1 if name.startswith("peak1") else 2,
            channel_votes=2, feature_wall_seconds=sum(v[1] for v in records.values())))
    save()


if __name__ == "__main__":
    main()
