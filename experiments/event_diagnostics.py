"""Read local Beacon labels, optionally compare held-out predictions and render plates."""
import argparse
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "2"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.signal import stft

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data"
RATE = 250
BANDS = ((.5, 4), (4, 8), (8, 12), (12, 16), (16, 22), (22, 30))


def intervals(labels):
    """Return half-open intervals on the one-second label grid."""
    edges = np.flatnonzero(np.diff(np.r_[False, labels.astype(bool), False]))
    return edges.reshape(-1, 2)


def stats(values):
    if len(values) == 0:
        return None
    lo, median, hi = np.quantile(values, [.05, .5, .95])
    return dict(count=len(values), mean=float(np.mean(values)), median=float(median),
                p05=float(lo), p95=float(hi), min=float(np.min(values)), max=float(np.max(values)))


def read_night(data, record):
    target = np.load(data / f"target_{record}.npy", allow_pickle=False)
    if target.ndim != 1 or not np.isin(target, [0, 1]).all():
        raise ValueError(f"Expected a binary one-dimensional target for night {record}")
    signal = np.load(data / f"signal_{record}.npy", mmap_mode="r", allow_pickle=False)
    if signal.shape != (12, len(target) * RATE) or signal.dtype != np.float32:
        raise ValueError(f"Unexpected signal/target shape for night {record}")
    return target, signal


def prediction_for(frame, record, target, fold):
    part = frame.loc[frame.record == record].sort_values("second")
    if (not np.array_equal(part.second, np.arange(len(target)))
            or not np.array_equal(part.target, target)
            or not part.fold.eq(fold).all()
            or not part.prediction.isin([0, 1]).all()):
        raise ValueError(f"Predictions do not align with night {record} and fold {fold}")
    return part.prediction.to_numpy(dtype=bool)


def powers(signal):
    """Logarithmic amplitude and Welch-style mean band energy for complete seconds."""
    epochs = signal.reshape(12, -1, RATE)
    amp = np.mean(epochs.astype(np.float64) ** 2, axis=(1, 2))
    centered = epochs - epochs.mean(axis=-1, keepdims=True)
    spectrum = np.mean(abs(np.fft.rfft(centered * np.hanning(RATE))) ** 2, axis=1)
    hz = np.fft.rfftfreq(RATE, 1 / RATE)
    power = [amp] + [spectrum[:, (hz >= lo) & (hz < hi)].mean(axis=1) for lo, hi in BANDS]
    return 10 * np.log10(np.maximum(np.stack(power, axis=-1), np.finfo(np.float64).tiny))


def choose_examples(events, count):
    candidates = [e for e in events if e["full_view"]]
    if not candidates:
        return []
    median = np.median([e["duration"] for e in candidates])
    candidates.sort(key=lambda e: (abs(e["duration"] - median), e["record"], e["start"]))
    selected, seen = [], set()
    for event in candidates:
        if event["record"] not in seen:
            seen.add(event["record"])
            selected.append(event)
    selected.extend(event for event in candidates if event not in selected)
    return selected[:count]


def plate(data, channels, examples, predictions, output, title):
    fig, axes = plt.subplots(len(channels), 2 * len(examples), squeeze=False,
                             figsize=(4.5 * len(examples), 18), layout="constrained")
    views = []
    for event in examples:
        record, start, end, duration = (event[k] for k in ("record", "start", "end", "duration"))
        left, right = start - duration, end + duration
        array = np.load(data / f"signal_{record}.npy", mmap_mode="r", allow_pickle=False)
        raw = np.asarray(array[:, left * RATE:right * RATE])
        f, t, z = stft(raw, RATE, nperseg=2 * RATE, noverlap=7 * RATE // 4,
                      boundary=None, padded=False, detrend="constant")
        match = (f >= .5) & (f <= 30)
        db = 20 * np.log10(np.maximum(abs(z[:, match]), 1e-12))
        predict = intervals(predictions[record][left:right]) - duration if record in predictions else []
        views.append((raw, t - duration, f[match], db, predict, duration))
    for channel, name in enumerate(channels):
        amplitudes = [np.abs(view[0][channel]) for view in views]
        ymax = max(float(np.quantile(np.concatenate(amplitudes), .99)), 1e-6)
        low, high = np.quantile(np.concatenate([v[3][channel].ravel() for v in views]), [.05, .98])
        for i, (raw, times, hz, db, predict, duration) in enumerate(views):
            ax, bx = axes[channel, 2 * i:2 * i + 2]
            ax.plot(np.arange(raw.shape[1]) / RATE - duration, raw[channel],
                    color="#273e58", linewidth=.48)
            ax.set_ylim(-ymax, ymax)
            bx.pcolormesh(times, hz, db[channel], shading="auto", cmap="magma",
                          vmin=low, vmax=max(low + .01, high), rasterized=True)
            ax.axvspan(0, duration, color="#176b99", alpha=.15)
            for panel in ax, bx:
                for boundary in (0, duration):
                    panel.axvline(boundary, color="#46a9df", linewidth=.8)
                for begin, finish in predict:
                    panel.axvspan(begin, finish, ymin=.91, ymax=1, color="#1ad1a0", alpha=.8)
                panel.set_xlim(-duration, 2 * duration)
                panel.tick_params(labelsize=7, labelbottom=channel == len(channels) - 1)
            ax.set_ylabel(f"{name}\nµV" if i == 0 else "µV", fontsize=8)
            bx.set_ylabel("Hz", fontsize=7)
            if channel == 0:
                example = examples[i]
                ax.set_title(f"Night {example['record']} · {duration} s · Waveform")
                bx.set_title("Spectrogram")
            if channel == len(channels) - 1:
                ax.set_xlabel("Seconds from annotated onset")
                bx.set_xlabel("Seconds from annotated onset")
    fig.suptitle(title + " · Blue: annotated start and end · Green: predicted spans\n"
                 "Amplitude and color scales are shared per channel within this panel")
    fig.savefig(output, dpi=145)
    plt.close(fig)


def combine_plates(paths, output):
    sizes = []
    for path in paths:
        with Image.open(path) as plate_image:
            sizes.append(plate_image.size)
    width = max(w for w, _ in sizes)
    height = sum(h for _, h in sizes)
    with Image.new("RGB", (width, height), "white") as combined:
        top = 0
        for path, (w, h) in zip(paths, sizes):
            with Image.open(path) as plate_image:
                combined.paste(plate_image, ((width - w) // 2, top))
            top += h
        combined.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/event-diagnostics")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads((ROOT / "configs/cv.json").read_text())
    fold_by_night = {r: f["fold"] for f in config["folds"] for r in f["validation"]}
    channels = pd.read_csv(args.data / "channels.csv").sort_values("index")
    if channels["index"].to_list() != list(range(12)):
        raise ValueError("channels.csv must contain indices 0–11 exactly once")
    channels = channels.name.to_list()
    frame = pd.read_csv(args.predictions) if args.predictions else None
    predictions, events, response = {}, [], []
    night_errors = {}
    for record, fold in sorted(fold_by_night.items()):
        target, signal = read_night(args.data, record)
        pred = None if frame is None else prediction_for(frame, record, target, fold)
        annotated = intervals(target)
        if pred is not None:
            predictions[record] = pred
            predicted = intervals(pred)
            hits = np.bincount([int(((annotated[:, 0] < end) & (annotated[:, 1] > begin)).sum())
                                for begin, end in predicted], minlength=2)
            night_errors[record] = dict(false_alert_runs=int(hits[0]),
                                        false_alerts_per_hour=float(hits[0] * 3600 / len(target)),
                                        merged_prediction_runs=int(hits[2:].sum()))
        for begin, end in annotated:
            begin, end = int(begin), int(end)
            duration = end - begin
            left, right = begin - duration, end + duration
            event = dict(record=record, start=begin, end=end, duration=duration,
                         full_view=left >= 0 and right <= len(target), category="unknown")
            if pred is not None:
                coverage = float(pred[begin:end].mean())
                overlaps = predicted[(predicted[:, 0] < end) & (predicted[:, 1] > begin)]
                event.update(coverage=coverage, category=("missed" if coverage == 0 else
                             "easy" if coverage >= .8 else "partial"),
                             overlapping_predictions=len(overlaps))
                if len(overlaps):
                    intersection = np.minimum(overlaps[:, 1], end) - np.maximum(overlaps[:, 0], begin)
                    best = overlaps[np.argmax(intersection)]
                    event.update(onset_error=int(best[0] - begin), offset_error=int(best[1] - end))
            events.append(event)
            if not event["full_view"] or target[left:begin].any() or target[end:right].any():
                continue
            pre, during, post = (powers(signal[:, a * RATE:b * RATE])
                                 for a, b in ((left, begin), (begin, end), (end, right)))
            delta = during - (pre + post) / 2
            changed = (abs(delta) >= 3) & (abs(delta) > abs(pre - post))
            response.append((delta, changed))
    durations = [e["duration"] for e in events]
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    counts = np.bincount(durations) if durations else []
    if len(counts):
        ax.bar(np.arange(len(counts)), counts, color="#28598a", width=.9)
        summary = stats(durations)
        ax.axvspan(summary["p05"], summary["p95"], color="#54a59d", alpha=.2,
                   label="Central 90% interval")
        ax.legend()
    ax.set(title="Annotated arousal durations", xlabel="Duration (s)", ylabel="Event count")
    fig.savefig(args.output / "durees.png", dpi=150)
    plt.close(fig)
    labels = ({"unknown": "Annotated examples"} if frame is None else
              {"easy": "Easy: ≥80% covered", "partial": "Partial: >0% and <80% covered",
               "missed": "Missed: 0% covered"})
    category_results = {}
    plates = []
    for category, title in labels.items():
        group = [e for e in events if e["category"] == category]
        examples = choose_examples(group, 4)
        category_results[category] = dict(count=len(group), duration_seconds=stats([e["duration"] for e in group]),
                                          split_events=sum(e.get("overlapping_predictions", 0) > 1 for e in group),
                                          examples=examples)
        if examples:
            path = args.output / f"{category}.png"
            plate(args.data, channels, examples, predictions, path, title)
            plates.append(path)
    if plates and frame is not None:
        combine_plates(plates, args.output / "arousal-montage.png")
    report = dict(source="contiguous positive per-second targets", duration_seconds=stats(durations),
                  category_results=category_results, night_errors=night_errors,
                  onset_error_seconds=stats([e["onset_error"] for e in events if "onset_error" in e]),
                  offset_error_seconds=stats([e["offset_error"] for e in events if "offset_error" in e]),
                  eligible_channel_events=len(response), response_cutoff_db=3,
                  response_windows="two adjacent equally long all-negative intervals",
                  columns=["amplitude"] + [f"{lo:g}–{hi:g} Hz" for lo, hi in BANDS])
    if response:
        deltas, flags = (np.stack(a) for a in zip(*response))
        report["channel_response"] = sorted([
            dict(channel=name, any_response_rate=float(flags[:, i].any(axis=1).mean()),
                 increase_rate=(flags[:, i] & (deltas[:, i] > 0)).mean(axis=0).tolist(),
                 decrease_rate=(flags[:, i] & (deltas[:, i] < 0)).mean(axis=0).tolist(),
                 median_delta_db=np.median(deltas[:, i], axis=0).tolist())
            for i, name in enumerate(channels)], key=lambda row: -row["any_response_rate"])
    (args.output / "diagnostics.json").write_text(json.dumps(report, indent=2) + "\n")
    pd.DataFrame(events).to_csv(args.output / "events.csv", index=False)


if __name__ == "__main__":
    main()
