"""Audit complete-night predictions and save aggregate DINO results."""
import argparse
from hashlib import sha256
import json
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def check(frame, result):
    y = frame.target
    p = frame.prediction
    scores = (f1_score(y, p), precision_score(y, p), recall_score(y, p), accuracy_score(y, p))
    expected = [result[m] for m in ("f1", "precision", "recall", "accuracy")]
    np.testing.assert_allclose(scores, expected, atol=1e-12)
    assert len(frame) == result["seconds"]


def bootstrap(first, second):
    assert np.array_equal(first[:, 2], second[:, 2])
    nights = np.random.default_rng(42).integers(0, len(first), size=(20_000, len(first)))

    def f1(counts):
        tp, alerts, truth = counts[nights].sum(axis=1).T
        return 2 * tp / (alerts + truth)

    delta = f1(second) - f1(first)
    low, med, high = np.quantile(delta, (.025, .5, .975))
    return dict(low=float(low), median=float(med), high=float(high), repetitions=len(delta), seed=42)


def missed_and_partial(expected, actual):
    edges = np.flatnonzero(np.diff(np.r_[False, expected, False])).reshape(-1, 2)
    miss = partial = 0
    for start, stop in edges:
        overlap = actual[start:stop].sum()
        if overlap:
            partial += stop - start - overlap
        else:
            miss += stop - start
    return miss, partial


def error_budget(frame):
    """Counterfactual diagnosis using labels from complete development nights."""
    tp = fp_isolated = fp_overlap = fn_isolated = fn_overlap = 0
    for _, g in frame.groupby("record"):
        y = g.target.to_numpy(bool)
        p = g.prediction.to_numpy(bool)
        tp += int((y & p).sum())
        miss, partial = missed_and_partial(y, p)
        fn_isolated += int(miss)
        fn_overlap += int(partial)
        miss, partial = missed_and_partial(p, y)
        fp_isolated += int(miss)
        fp_overlap += int(partial)
    fp = fp_isolated + fp_overlap
    fn = fn_isolated + fn_overlap
    assert fn == int((frame.target == 1).sum()) - tp
    assert fp == int((frame.prediction == 1).sum()) - tp

    def corrected_f1(add=0, remove=0):
        return 2 * (tp + add) / (2 * tp + fp + fn + add - remove)

    goal = .86
    gap = goal * (2 * tp + fp + fn) - 2 * tp
    return dict(tp=tp, fp=fp, fn=fn, completely_missed_event_seconds=fn_isolated,
                uncovered_seconds_in_hit_events=fn_overlap,
                isolated_false_positive_seconds=fp_isolated,
                excess_seconds_in_overlapping_predictions=fp_overlap,
                if_all_completely_missed_events_recovered=corrected_f1(add=fn_isolated),
                if_all_isolated_false_positives_removed=corrected_f1(remove=fp_isolated),
                if_all_overlapping_intervals_repaired=corrected_f1(add=fn_overlap, remove=fp_overlap),
                local_hypothetical_f1_target=goal,
                needed_corrected_fn_if_fp_fixed=ceil(gap / (2 - goal)),
                needed_removed_fp_if_fn_fixed=ceil(gap / goal))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    config = Path(__file__).resolve().parents[1] / "configs/cv.json"
    folds = json.loads(config.read_text())["folds"]
    targets = pd.read_csv(args.targets, usecols=["record", "second", "target"])
    targets = targets.sort_values(["record", "second"]).reset_index(drop=True)
    assigned = {r: f["fold"] for f in folds for r in f["validation"]}
    results = {}
    counts = {}
    errors = {}
    for path in sorted(args.out.glob("*_predictions.csv")):
        name = path.stem.removesuffix("_predictions")
        result = json.loads((args.out / f"{name}.json").read_text())
        frame = pd.read_csv(path).sort_values(["record", "second"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(frame[targets.columns], targets)
        assert (frame.record.map(assigned) == frame.fold).all()
        assert np.isfinite(frame[["score", "threshold"]]).all().all()
        assert (frame.prediction == (frame.score >= frame.threshold)).all()
        check(frame, result["pooled"])
        for fold, subset in frame.groupby("fold"):
            check(subset, result["folds"][fold])
        by_night = []
        for night, subset in frame.groupby("record"):
            check(subset, result["per_night"][str(night)])
            p = subset.prediction
            y = subset.target
            by_night.append([(p & y).sum(), p.sum(), y.sum()])
        counts[name] = np.array(by_night)
        results[name] = result
        if name == "strong_control" or name.startswith("strong_dino_"):
            errors[name] = error_budget(frame)
    paired = {}
    for name in results:
        if name.startswith("strong_dino_"):
            reference = "strong_control"
        elif name.startswith("dino_trailing_"):
            reference = "causal_detector_control"
        else:
            continue
        paired[name] = dict(reference=reference, **bootstrap(counts[reference], counts[name]))
    supplement = {
        name: json.loads((args.out / f"{name}.json").read_text())
        for name in ("batch_one_latency", "stream_metadata")
        if (args.out / f"{name}.json").exists()
    }
    numeric = "strong_dino_past_numeric"
    vision_addition = {}
    if numeric in counts:
        for name in ("strong_dino_past_frozen", "strong_dino_past_vision", "strong_dino_robust_frozen",
                     "strong_dino_robust_lora", "strong_dino_robust_lora_e12"):
            if name in counts:
                vision_addition[name] = dict(reference=numeric, **bootstrap(counts[numeric], counts[name]))
    matched = {}
    comparisons = (
        ("strong_dino_raw_frozen", "strong_dino_past_frozen"),
        ("strong_dino_raw_frozen", "strong_dino_robust_frozen"),
        ("strong_dino_robust_frozen", "strong_dino_smooth_frozen"),
        ("strong_dino_robust_lora", "strong_dino_smooth_lora"),
        ("strong_dino_robust_frozen", "strong_dino_robust_lora"),
        ("strong_dino_robust_lora", "strong_dino_robust_lora_e12"),
        ("strong_dino_robust_lora", "strong_dino_ensemble_numeric"),
        ("strong_dino_robust_lora", "strong_dino_ensemble_smooth"),
        ("strong_dino_past_numeric", "strong_dino_numeric_asymmetric"),
    )
    for reference, name in comparisons:
        if reference in counts and name in counts:
            matched[name] = dict(reference=reference, **bootstrap(counts[reference], counts[name]))
    summary = dict(protocol_sha256=sha256(config.read_bytes()).hexdigest(),
                   verified_seconds=len(targets), results=results, error_budget=errors,
                   paired_night_bootstrap=paired, vision_vs_numeric_bootstrap=vision_addition,
                   matched_comparisons=matched, **supplement)
    args.report.write_text(json.dumps(summary, indent=2) + "\n")
    for name, result in results.items():
        p = result["pooled"]
        print(name, *(f"{p[k]:.6f}" for k in ("f1", "precision", "recall", "false_alerts_per_hour")),
              f"short misses {p['short_misses']}", paired.get(name, {}))


if __name__ == "__main__":
    main()
