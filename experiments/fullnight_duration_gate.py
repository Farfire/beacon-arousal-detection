"""Replay standalone neural architectures and duration-gated rescue on saved scores."""

import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "2"

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.signal import find_peaks

from fullnight_analyze import Y, blend, cal_score, evaluate
from fullnight_common import load_protocol
from fullnight_events import runs
from fullnight_neural_replay import VARIANTS, score_member
from fullnight_short_eval import CONFIGS, event_metrics


def proposals(baseline, permissive, evidence):
    """Only add a short run that cannot touch or extend an existing detection."""
    return [
        (start, stop, float(evidence[start:stop].mean()))
        for start, stop in runs(permissive)
        if 3 <= stop - start <= 5 and not baseline[max(0, start - 1):stop + 1].any()
    ]


def peak_proposals(baseline, tcn_ratio, evidence):
    peaks, _ = find_peaks(tcn_ratio, distance=4, height=.5)
    return [
        (int(peak) - 1, int(peak) + 2, float(evidence[peak - 1:peak + 2].mean()))
        for peak in peaks
        if not baseline[max(0, peak - 2):peak + 3].any()
    ]


def acceptance_cut(cal_nights, baseline, candidates):
    labels = sum(int(Y[r].sum()) for r in cal_nights)
    positives = sum(int(baseline[r].sum()) for r in cal_nights)
    hits = sum(int(Y[r][baseline[r]].sum()) for r in cal_nights)
    candidates_with_labels = [
        (quality, stop - start, int(Y[r][start:stop].sum()))
        for r in cal_nights for start, stop, quality in candidates[r]
    ]
    if not candidates_with_labels:
        return None
    quality, lengths, true_hits = np.asarray(candidates_with_labels).T
    grid = np.unique(np.quantile(quality, np.linspace(0, 1, 201)))[::-1]
    best, cutoff = 2 * hits / max(1, labels + positives), None
    for threshold in grid:
        accepted = quality >= threshold
        f1 = 2 * (hits + true_hits[accepted].sum()) / max(1, labels + positives + lengths[accepted].sum())
        if f1 > best:
            best, cutoff = f1, float(threshold)
    return cutoff


def rescue(baseline, candidates, cutoff):
    prediction = baseline.copy()
    if cutoff is not None:
        for start, stop, quality in candidates:
            if quality >= cutoff:
                prediction[start:stop] = True
    assert np.all(prediction[baseline])
    return prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--specialist", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    report = {}
    for protocol in ("v1", "lono"):
        config, fingerprint = load_protocol(protocol)
        gates = ("ensemble_proposals", "independent_proposals", "tcn_peak_proposals")
        if args.specialist:
            gates += ("short_tree_verifier",)
        variants = ("candidate_c", *CONFIGS, *gates)
        choices = {name: {} for name in variants}
        for fold in config["folds"]:
            i = fold["fold"]
            directory = args.bank / f"{protocol}_fold{i}"
            members = []
            thresholds = []
            for model in CONFIGS:
                scores, selected = score_member(directory, fold, model, VARIANTS["five_seed_reference"])
                cutoff = cal_score(fold, scores)[0]
                members.append(scores)
                thresholds.append(cutoff)
                choices[model][i] = (scores, cutoff, selected)
            ensemble = blend(members, (1, 1, 1))
            threshold = cal_score(fold, ensemble)[0]
            choices["candidate_c"][i] = (ensemble, threshold, "equal architecture average")
            baseline = {r: score >= threshold for r, score in ensemble.items()}
            ratios = {r: np.stack([m[r] / max(t, 1e-8) for m, t in zip(members, thresholds)]) for r in ensemble}
            tree = {}
            if args.specialist:
                stem = args.specialist / f"{protocol}_fold{i}"
                meta = json.loads(stem.with_suffix(".json").read_text())
                assert meta["fold"] == fold and meta["protocol_sha256"] == fingerprint
                with np.load(stem.with_suffix(".npz")) as stored:
                    tree = {r: stored[str(r)] for r in ensemble}
                assert all(tree[r].shape == ensemble[r].shape and np.isfinite(tree[r]).all() for r in ensemble)
            for name in gates:
                shortlist = {}
                for r, score in ensemble.items():
                    evidence = np.median(ratios[r], axis=0)
                    if name == "short_tree_verifier":
                        shortlist[r] = peak_proposals(baseline[r], ratios[r][1], tree[r])
                        continue
                    if name == "tcn_peak_proposals":
                        shortlist[r] = peak_proposals(baseline[r], ratios[r][1], evidence)
                        continue
                    permissive = (score >= .5 * threshold if name == "ensemble_proposals"
                                  else ratios[r].max(axis=0) >= .5)
                    shortlist[r] = proposals(baseline[r], permissive, evidence)
                cutoff = acceptance_cut(fold["calibration"], baseline, shortlist)
                predictions = {r: rescue(base, shortlist[r], cutoff).astype(float) for r, base in baseline.items()}
                choices[name][i] = (predictions, 1., dict(
                    baseline_threshold=threshold, verifier_threshold=cutoff,
                    heldout_proposals=sum(len(shortlist[r]) for r in fold["validation"]),
                    heldout_eligible_short_misses=sum(
                        any(max(a, x) < min(b, y) for x, y, _ in shortlist[r])
                        for r in fold["validation"] for a, b in runs(Y[r])
                        if b - a <= 5 and not baseline[r][a:b].any()
                    ),
                ))
        report[protocol] = dict(protocol_sha256=fingerprint, variants={})
        for name, decision in choices.items():
            summary, frame = evaluate(name, config["folds"], decision)
            assert len(frame) == 281520 and not frame.duplicated(["record", "second"]).any()
            if name in gates:
                summary["pooled"].pop("average_precision", None)
                for metrics in [*summary["folds"], *summary["per_night"].values()]:
                    metrics.pop("average_precision", None)
            summary["events"] = event_metrics(frame)
            frame.to_csv(args.output / f"{protocol}_{name}.csv.gz", index=False)
            report[protocol]["variants"][name] = summary
            print(protocol, name, summary["pooled"]["f1"], summary["events"], flush=True)
    report["runtime_seconds"] = round(time.monotonic() - t0, 2)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
