"""Neural-only matched seed and schedule replay with a per-event threshold audit."""
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "2"

import argparse
import json
from pathlib import Path

import numpy as np
from fullnight_analyze import blend, cal_score, evaluate, select
from fullnight_common import load_protocol
from fullnight_events import runs
from fullnight_short_eval import CONFIGS, event_metrics


VARIANTS = {
    "five_seed_reference": (("", tuple(range(5))),),
    "two_seed_32": (("", (0, 1)),),
    "two_seed_64": (("_E64", (0, 1)),),
    "five_seed_schedule_mix": (("_E64", (0, 1)), ("", (2, 3, 4))),
}


def score_member(directory, fold, model, groups):
    schedules = []
    for suffix, seeds in groups:
        seed_banks = []
        for seed in seeds:
            with np.load(directory / f"{CONFIGS[model]}{suffix}_s{seed}.npz") as bank:
                seed_banks.append(dict(bank))
        assert all(bank.keys() == seed_banks[0].keys() for bank in seed_banks)
        by_epoch = {
            epoch: {r: np.mean([bank[f"e{epoch}_{r}"] for bank in seed_banks], axis=0)
                    for r in fold["calibration"] + fold["validation"]}
            for epoch in sorted({int(key[1:].split("_")[0]) for key in seed_banks[0]})
        }
        scores, _, selection = select(fold, by_epoch)
        schedules.append((scores, len(seeds), selection))
    return blend([s[0] for s in schedules], [s[1] for s in schedules]), [s[2] for s in schedules]


def inspect_events(frame):
    misses = []
    by_duration = {"short": [0, 0], "longer": [0, 0]}
    isolated_false_alarms = 0
    boundary_false_seconds = 0
    for night, group in frame.groupby("record"):
        label = group.target.to_numpy()
        decision = group.prediction.to_numpy()
        score = group.score.to_numpy()
        threshold = float(group.threshold.iloc[0])
        for a, b in runs(label):
            short = b - a <= 5
            bucket = by_duration["short" if short else "longer"]
            bucket[0] += 1
            if decision[a:b].any():
                continue
            bucket[1] += 1
            if short:
                misses.append((int(night), int(a), int(b), float(score[a:b].max()), threshold))
        for a, b in runs(decision):
            if label[a:b].any():
                boundary_false_seconds += int((label[a:b] == 0).sum())
            else:
                isolated_false_alarms += 1
    examples = sorted(misses, key=lambda row: row[4] - row[3])
    return dict(by_duration=by_duration,
                short_misses_within_0_05=sum(row[4] - row[3] <= .05 for row in misses),
                short_misses_below_half_cutoff=sum(row[3] < .5 * row[4] for row in misses),
                boundary_false_positive_seconds=boundary_false_seconds,
                isolated_false_alarms=isolated_false_alarms,
                examples=[examples[0], examples[-1]] if examples else [])


def score_fresh_tcn(directory, fold, fingerprint, arm):
    names = ("tcn_s5", "tcn_s6")
    archives = []
    for name in names:
        metadata = json.loads((directory / f"{name}.json").read_text())
        assert (metadata["arm"], metadata["fold"], metadata["protocol_sha256"]) == (arm, fold, fingerprint)
        assert metadata["versions"]["cuda"] and metadata["short_event_loss_weight"] == 1
        with np.load(directory / f"{name}.npz") as archive:
            archives.append(dict(archive))
    nights = fold["calibration"] + fold["validation"]
    epochs = sorted({int(key[1:].split("_")[0]) for key in archives[0]})
    assert all(set(a) == {f"e{e}_{r}" for e in epochs for r in nights} for a in archives)
    return select(fold, {e: {r: np.mean([a[f"e{e}_{r}"] for a in archives], axis=0)
                             for r in nights} for e in epochs})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trained", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = {}
    for protocol in ("v1", "lono"):
        config, fingerprint = load_protocol(protocol)
        results[protocol] = dict(protocol_sha256=fingerprint, variants={})
        for name, groups in VARIANTS.items():
            decisions = {}
            for fold in config["folds"]:
                directory = args.bank / f'{protocol}_fold{fold["fold"]}'
                members = [score_member(directory, fold, model, groups) for model in CONFIGS]
                scores = blend([s[0] for s in members], (1, 1, 1))
                decisions[fold["fold"]] = (scores, cal_score(fold, scores)[0],
                                           dict(zip(CONFIGS, (s[1] for s in members))))
            result, frame = evaluate(name, config["folds"], decisions)
            assert len(frame) == 281520 and frame.groupby(["record", "second"]).size().max() == 1
            result["events"] = event_metrics(frame)
            if name == "five_seed_reference":
                result["error_audit"] = inspect_events(frame)
            frame.to_csv(args.output / f"{protocol}_{name}.csv.gz", index=False)
            results[protocol]["variants"][name] = result
            print(protocol, name, result["pooled"]["f1"], result["events"], flush=True)
        if args.trained:
            frozen = {f["fold"]: [score_member(args.bank / f'{protocol}_fold{f["fold"]}', f, model,
                                                 VARIANTS["five_seed_reference"])[0] for model in CONFIGS]
                      for f in config["folds"]}
            for arm in ("control", "reduced", "despike", "longer"):
                standalone, ensemble = {}, {}
                for fold in config["folds"]:
                    i = fold["fold"]
                    fresh, cutoff, selection = score_fresh_tcn(args.trained / arm / f"{protocol}_fold{i}",
                                                                fold, fingerprint, arm)
                    standalone[i] = (fresh, cutoff, selection)
                    gru, tcn, unet = frozen[i]
                    mixed = blend([gru, blend([tcn, fresh], (5, 2)), unet], (1, 1, 1))
                    ensemble[i] = (mixed, cal_score(fold, mixed)[0], selection)
                for suffix, chosen in (("tcn", standalone), ("ensemble", ensemble)):
                    name = f"{arm}_{suffix}"
                    result, frame = evaluate(name, config["folds"], chosen)
                    assert len(frame) == 281520 and np.isfinite(frame.score).all()
                    result["events"] = event_metrics(frame)
                    frame.to_csv(args.output / f"{protocol}_{name}.csv.gz", index=False)
                    results[protocol]["variants"][name] = result
                    print(protocol, name, result["pooled"]["f1"], result["events"], flush=True)
    path = args.output / "summary.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(results, indent=2) + "\n")
    temporary.replace(path)


if __name__ == "__main__":
    main()
