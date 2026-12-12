"""Audit C and score the paired TCN experiment, with calibration-only epochs and thresholds."""

import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "2"

import argparse
import json
from pathlib import Path

import numpy as np

from fullnight_analyze import blend, cal_score, evaluate, select, Y
from fullnight_common import load_protocol
from fullnight_events import runs


CONFIGS = {
    "gru": "gru_rankgauss_L256_pwsqrt_d0.1",
    "tcn": "tcn_rankgauss_L256_pwsqrt_d0.1",
    "unet": "unet_rankgauss_L2048_pwsqrt_d0.1",
}


def ensemble_member(fold, dirs, model):
    nights = fold["calibration"] + fold["validation"]
    banks = []
    for seed, directory in enumerate(dirs):
        with np.load(directory / f"{CONFIGS[model]}_s{seed}.npz") as bank:
            assert set(bank.files) == {f"e{e}_{r}" for e in (4, 8, 16, 32) for r in nights}
            banks.append(dict(bank))
    epochs = {
        epoch: {
            r: np.mean([bank[f"e{epoch}_{r}"] for bank in banks], axis=0)
            for r in nights
        }
        for epoch in (4, 8, 16, 32)
    }
    scores, _, selection = select(fold, epochs)
    return scores, selection


def event_metrics(predictions):
    totals = dict(short_total=0, short_missed=0, short_positive_seconds=0,
                  short_recovered_seconds=0, false_alarm_runs=0)
    for _, frame in predictions.groupby("record"):
        label = frame.target.to_numpy()
        decision = frame.prediction.to_numpy()
        for start, end in runs(label):
            if end - start <= 5:
                recovered = int(decision[start:end].sum())
                totals["short_total"] += 1
                totals["short_missed"] += recovered == 0
                totals["short_positive_seconds"] += int(end - start)
                totals["short_recovered_seconds"] += recovered
        totals["false_alarm_runs"] += sum(not label[start:end].any() for start, end in runs(decision))
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trained", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    names = ("candidate_c", "cuda_control", "short_weight_2x") if args.trained else ("candidate_c",)
    result = {}
    for proto in ("v1", "lono"):
        config, fingerprint = load_protocol(proto)
        folds = config["folds"]
        choices = {name: {} for name in names}
        for fold in folds:
            index = fold["fold"]
            subdir = f"{proto}_fold{index}"
            frozen = args.frozen / subdir
            gru, gru_epoch = ensemble_member(fold, [frozen] * 5, "gru")
            unet, unet_epoch = ensemble_member(fold, [frozen] * 5, "unet")
            for name in names:
                dirs = [frozen] * 5
                if name != "candidate_c":
                    dirs[:2] = [args.trained / name / subdir] * 2
                    for seed, directory in enumerate(dirs[:2]):
                        meta = json.loads((directory / f"{CONFIGS['tcn']}_s{seed}.json").read_text())
                        assert meta["fold"] == fold and meta["protocol_sha256"] == fingerprint
                        assert meta["short_event_loss_weight"] == (2 if name == "short_weight_2x" else 1)
                        assert meta["versions"]["cuda"] and "A100" in meta["versions"]["device"]
                tcn, tcn_epoch = ensemble_member(fold, dirs, "tcn")
                scores = blend([gru, tcn, unet], (1, 1, 1))
                assert all(len(score) == len(Y[r]) and np.isfinite(score).all() for r, score in scores.items())
                choices[name][index] = (scores, cal_score(fold, scores)[0],
                                        f"GRU {gru_epoch}; TCN {tcn_epoch}; U-Net {unet_epoch}")
        result[proto] = dict(protocol_sha256=fingerprint, variants={})
        for name in names:
            summary, predictions = evaluate(name, folds, choices[name])
            assert len(predictions) == sum(map(len, Y.values()))
            summary["events"] = event_metrics(predictions)
            summary["events_per_night"] = {
                int(r): event_metrics(frame) for r, frame in predictions.groupby("record")
            }
            result[proto]["variants"][name] = summary
            predictions.to_csv(args.output / f"{proto}_{name}.csv.gz", index=False)
            print(proto, name, summary["pooled"], summary["events"], flush=True)
    if args.trained:
        lono = result["lono"]["variants"]
        weighted, control = lono["short_weight_2x"], lono["cuda_control"]
        improved_nights = sum(
            metrics["f1"] > control["per_night"][r]["f1"]
            for r, metrics in weighted["per_night"].items()
        )
        checks = {
            "higher_pooled_f1_than_both_references": all(
                v["variants"]["short_weight_2x"]["pooled"]["f1"]
                > max(v["variants"][name]["pooled"]["f1"] for name in ("candidate_c", "cuda_control"))
                for v in result.values()
            ),
            "at_least_six_lono_nights_improved": improved_nights >= 6,
            "fewer_lono_short_misses": weighted["events"]["short_missed"] < control["events"]["short_missed"],
            "no_increase_in_lono_false_alarm_runs": (
                weighted["events"]["false_alarm_runs"] <= control["events"]["false_alarm_runs"]
            ),
        }
        result["decision"] = dict(consider_final_fit=all(checks.values()), improved_nights=improved_nights, checks=checks)
    summary = args.output / "summary.json"
    temporary = summary.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(summary)


if __name__ == "__main__":
    main()
