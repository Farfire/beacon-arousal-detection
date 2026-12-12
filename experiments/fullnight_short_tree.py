"""Fit a short-event decision tree independently of the neural score bank."""
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "2"

import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.ndimage import uniform_filter1d
import sklearn
from sklearn.tree import DecisionTreeClassifier

from fullnight_common import NIGHTS, load_protocol, load_y, neural_inputs, v1_fit_sample
from fullnight_events import runs


def features(x):
    # Keep one amplitude statistic and six relative band powers for each channel.
    channel = x[:, [i for i in range(120) if i % 10 == 0 or i % 10 >= 4]]
    local = uniform_filter1d(channel, 3, axis=0, mode="nearest")
    context = uniform_filter1d(channel, 15, axis=0, mode="nearest")
    return np.column_stack((local, local - context, x[:, 120:]))


def short_label(target):
    result = np.zeros(len(target), dtype=np.int8)
    for start, stop in runs(target):
        if 3 <= stop - start <= 5:
            result[start:stop] = 1
    return result


def main():
    directory = Path(sys.argv[1])
    directory.mkdir(parents=True, exist_ok=True)
    inputs = {r: features(x) for r, x in neural_inputs("rankgauss", list(NIGHTS)).items()}
    targets = {r: load_y(r) for r in NIGHTS}
    lengths = {r: len(y) for r, y in targets.items()}
    for protocol in ("v1", "lono"):
        config, fingerprint = load_protocol(protocol)
        for fold in config["folds"]:
            start = time.monotonic()
            fit = fold["fit"]
            x = np.concatenate([inputs[r] for r in fit])
            y = np.concatenate([short_label(targets[r]) for r in fit])
            seed = config["seed"] + fold["fold"]
            if protocol == "v1":
                ids = v1_fit_sample(fold, seed, lengths)
                x, y = x[ids], y[ids]
            estimator = DecisionTreeClassifier(max_depth=5, min_samples_leaf=100,
                                               class_weight="balanced", random_state=seed)
            assert np.unique(y).tolist() == [0, 1]
            estimator.fit(x, y)
            path = directory / f"{protocol}_fold{fold['fold']}"
            np.savez_compressed(path.with_suffix(".npz"), **{
                str(r): estimator.predict_proba(inputs[r])[:, 1].astype(np.float32)
                for r in fold["calibration"] + fold["validation"]
            })
            path.with_suffix(".json").write_text(json.dumps(dict(
                fold=fold, protocol_sha256=fingerprint, seed=seed, settings=estimator.get_params(),
                features=x.shape[1], fit_rows=len(y), short_positive_rows=int(y.sum()),
                versions=dict(sklearn=sklearn.__version__, numpy=np.__version__),
                seconds=round(time.monotonic() - start, 3),
            ), indent=2))
            print(protocol, fold["fold"], "complete", flush=True)


if __name__ == "__main__":
    main()
