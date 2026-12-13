"""Fit and assemble the C + two despiked TCN seeds Kaggle candidate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

os.environ["BEACON_SHORT_WEIGHT"] = "1"

import numpy as np
import pandas as pd

import fullnight_final as final
import fullnight_neural as neural
from fullnight_common import RAW, calibrate, load_enriched, load_y, metrics, normalize_night


SEEDS = (5, 6)
CHANNEL_AMPLITUDE_COLUMNS = [10 * channel + kind for channel in range(12) for kind in range(4)]
CONFIG_PATH = Path(__file__).resolve().parents[1] / "reports/fullnight_neural/final_configs.json"


def despike(x):
    out = x.copy()
    amplitude = x[:, CHANNEL_AMPLITUDE_COLUMNS]
    left, middle, right = amplitude[:-2], amplitude[1:-1], amplitude[2:]
    midpoint = (left + right) * 0.5
    isolated = (np.abs(left - right) <= 0.5) & (np.abs(middle - midpoint) >= 3)
    out[1:-1, CHANNEL_AMPLITUDE_COLUMNS] = np.where(isolated, midpoint, middle)
    return out


def train(out):
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required")
    if len(CHANNEL_AMPLITUDE_COLUMNS) != 48:
        raise AssertionError("Expected four amplitude columns per channel")
    neural.CHECKPOINTS = (4, 8, 16, 32)
    input_nights = final.FOLD["fit"] + final.FOLD["calibration"] + final.FOLD["validation"]
    inputs = {r: despike(normalize_night(load_enriched(r), "rankgauss")) for r in input_nights}
    labels = {r: load_y(r) for r in final.FOLD["fit"] + final.FOLD["calibration"]}
    mask = {r: np.ones(len(labels[r]), dtype=bool) for r in final.FOLD["fit"]}
    out.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        name = f"tcn_rankgauss_L256_pwsqrt_d0.1_despiked_s{seed}"
        metadata, archive = out / f"{name}.json", out / f"{name}.npz"
        if metadata.exists() and archive.exists():
            old = json.loads(metadata.read_text())
            if old.get("input_transform") != "isolated amplitude excursion >=3 with neighbors agreeing <=0.5" or old.get("seed") != 1000 * final.SEED + seed:
                raise RuntimeError(f"Refusing mismatched checkpoint: {metadata}")
            continue
        spec = dict(norm="rankgauss", model="tcn", L=256, pos_weight="sqrt", dropout=0.1,
                    weight_decay=1e-2, seed=1000 * final.SEED + seed, name=name)
        outcome = neural.train_one(spec, inputs, labels, mask, final.FOLD, out)
        outcome.update(input_transform="isolated amplitude excursion >=3 with neighbors agreeing <=0.5",
                       feature_count=126, seed_id=seed,
                       code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       trainer_sha256=hashlib.sha256(Path(neural.__file__).read_bytes()).hexdigest(),
                       versions=dict(python=platform.python_version(), numpy=np.__version__,
                                     torch=torch.__version__, cuda=torch.version.cuda,
                                     device=torch.cuda.get_device_name()))
        temporary = metadata.with_suffix(".tmp")
        temporary.write_text(json.dumps(outcome, indent=2) + "\n")
        temporary.replace(metadata)
        (out / "progress").write_text(f"{seed - SEEDS[0] + 1}/{len(SEEDS)}\n")
        print(f"completed despiked TCN seed {seed}", flush=True)


def load_selected(directory, config, seeds, y_calibration, calibration_nights, scoring_nights):
    arrays = []
    for seed in seeds:
        path = directory / f"{config}_s{seed}.npz"
        with np.load(path) as stored:
            arrays.append(dict(stored))
    epochs = sorted({int(key[1:].split("_")[0]) for key in arrays[0]})
    nights = calibration_nights + scoring_nights
    expected = {f"e{epoch}_{night}" for epoch in epochs for night in nights}
    if any(set(arr) != expected for arr in arrays):
        raise AssertionError(f"Unexpected score bank keys for {config}")
    choices = {}
    for epoch in epochs:
        scores = {night: np.mean([arr[f"e{epoch}_{night}"] for arr in arrays], axis=0)
                  for night in nights}
        _, score = calibrate(y_calibration, np.concatenate([scores[r] for r in calibration_nights]))
        choices[epoch] = (score, scores)
    epoch = max(choices, key=lambda e: choices[e][0])
    return epoch, float(choices[epoch][0]), choices[epoch][1]


def submit(base, trained, output):
    configs = json.loads(CONFIG_PATH.read_text())["chosen"]
    calibration_nights, scoring_nights = final.FOLD["calibration"], final.FOLD["validation"]
    y_calibration = np.concatenate([load_y(r) for r in calibration_nights])
    selected, decisions = {}, {}
    for model, config in configs.items():
        seeds = (5, 6) if model == "tcn" else tuple(range(5))
        directory = trained if model == "tcn" else base
        bank_config = config + "_despiked" if model == "tcn" else config
        epoch, cal_f1, scores = load_selected(directory, bank_config, seeds, y_calibration,
                                              calibration_nights, scoring_nights)
        selected[model] = dict(config=bank_config, seeds=len(seeds), epoch=epoch,
                               calibration_f1=cal_f1)
        decisions[model] = scores
    tcn_base_epoch, tcn_base_cal, tcn_base_scores = load_selected(
        base, configs["tcn"], tuple(range(5)), y_calibration, calibration_nights, scoring_nights)
    tcn_new_epoch, tcn_new_cal, tcn_new_scores = load_selected(
        trained, configs["tcn"] + "_despiked",
        SEEDS, y_calibration, calibration_nights, scoring_nights)
    tcn = {r: (5 * tcn_base_scores[r] + 2 * tcn_new_scores[r]) / 7 for r in calibration_nights + scoring_nights}
    score = {r: np.mean([decisions["gru"][r], tcn[r], decisions["unet"][r]], axis=0)
             for r in calibration_nights + scoring_nights}
    cal_score = np.concatenate([score[r] for r in calibration_nights])
    threshold, cal_f1 = calibrate(y_calibration, cal_score)
    sample = pd.read_csv(RAW / "sample.csv")
    prediction = pd.concat([
        pd.DataFrame({"identifier": r * 100000 + np.arange(len(score[r])),
                      "target": (score[r] >= threshold).astype(np.int8)})
        for r in scoring_nights
    ], ignore_index=True)
    submission = sample[["identifier"]].merge(prediction, on="identifier", how="left",
                                               validate="one_to_one", sort=False)
    if (len(submission) != 145260 or not submission.identifier.equals(sample.identifier)
            or submission.isna().any().any() or set(submission.target.unique()) - {0, 1}):
        raise AssertionError("Submission does not match the competition sample")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "submission_despiked_tcn.csv"
    submission.to_csv(path, index=False)
    manifest = dict(candidate="C neural ensemble + two despiked TCN seeds",
                    base_candidate="C_neural_only", fold=final.FOLD, refit_after_calibration=False,
                    architecture_weights={"gru": 1, "tcn": 1, "unet": 1},
                    tcn_seed_weights={"existing": 5, "despiked": 2},
                    tcn_epochs={"existing": tcn_base_epoch, "despiked": tcn_new_epoch},
                    tcn_calibration_f1={"existing": tcn_base_cal, "despiked": tcn_new_cal},
                    neural=selected, threshold=float(threshold),
                    calibration=metrics(y_calibration, (cal_score >= threshold).astype(int), cal_score),
                    rows=len(submission), predicted_positive_seconds=int(submission.target.sum()),
                    predicted_positive_rate=float(submission.target.mean()),
                    submission_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    created=time.strftime("%Y-%m-%d %H:%M %Z"),
                    note="Calibration metrics are not held-out performance; Kaggle result is separate.")
    (output / "manifest_despiked_tcn.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_train = sub.add_parser("train")
    p_train.add_argument("output", type=Path)
    p_submit = sub.add_parser("submit")
    p_submit.add_argument("base_scores", type=Path)
    p_submit.add_argument("trained_scores", type=Path)
    p_submit.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "train":
        train(args.output)
    else:
        submit(args.base_scores, args.trained_scores, args.output)


if __name__ == "__main__":
    main()
