"""Paired TCN fits for the full-night neural input and schedule experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform

os.environ["BEACON_EPOCHS"] = "4,8,16,32,48,64"

import numpy as np
import torch

import fullnight_neural as neural
from fullnight_common import NIGHTS, load_protocol, load_y, neural_inputs, v1_fit_sample


ARMS = {
    "control": ("all", (4, 8, 16, 32)),
    "reduced": ("reduced", (4, 8, 16, 32)),
    "despike": ("despike", (4, 8, 16, 32)),
    "longer": ("all", (4, 8, 16, 32, 48, 64)),
}
SEEDS = (5, 6)
AMP = [10 * channel + kind for channel in range(12) for kind in range(4)]
KEEP = [i for i in range(126) if i >= 120 or i % 10 == 0 or i % 10 >= 4]


def transform(x, mode):
    if mode == "all":
        return x
    if mode == "reduced":
        return x[:, KEEP].copy()
    out = x.copy()
    amp = x[:, AMP]
    left, middle, right = amp[:-2], amp[1:-1], amp[2:]
    midpoint = (left + right) * .5
    spike = (np.abs(left - right) <= .5) & (np.abs(middle - midpoint) >= 3)
    out[1:-1, AMP] = np.where(spike, midpoint, middle)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required")
    os.environ["BEACON_SHORT_WEIGHT"] = "1"
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    labels = {night: load_y(night) for night in NIGHTS}
    lengths = {night: len(y) for night, y in labels.items()}
    inputs = neural_inputs("rankgauss", list(NIGHTS))
    inputs_by_mode = {mode: {r: transform(x, mode) for r, x in inputs.items()}
                      for mode in ("all", "reduced", "despike")}
    completed = 0
    for protocol in ("v1", "lono"):
        config, fingerprint = load_protocol(protocol)
        for fold in config["folds"]:
            fold_index = fold["fold"]
            mask = {r: np.ones(lengths[r], dtype=bool) for r in fold["fit"]}
            if protocol == "v1":
                rows = v1_fit_sample(fold, config["seed"] + fold_index, lengths)
                lower = 0
                for r in fold["fit"]:
                    upper = lower + lengths[r]
                    mask[r][:] = False
                    mask[r][rows[(rows >= lower) & (rows < upper)] - lower] = True
                    lower = upper
                assert sum(int(m.sum()) for m in mask.values()) == 60000
            for arm, (mode, epochs) in ARMS.items():
                neural.CHECKPOINTS = epochs
                out = output / arm / f"{protocol}_fold{fold_index}"
                out.mkdir(parents=True, exist_ok=True)
                for seed in SEEDS:
                    spec = dict(name=f"tcn_s{seed}", model="tcn", L=256, pos_weight="sqrt",
                                dropout=.1, weight_decay=.01, seed=1000 * (config["seed"] + fold_index) + seed)
                    metadata = out / f"{spec['name']}.json"
                    archive = metadata.with_suffix(".npz")
                    provenance = dict(
                        fold=fold, protocol_sha256=fingerprint, arm=arm, feature_mode=mode,
                        feature_count=inputs_by_mode[mode][0].shape[1], epochs=list(epochs),
                        trainer_sha256=hashlib.sha256(Path(neural.__file__).read_bytes()).hexdigest(),
                        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        versions=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                                      cuda=torch.version.cuda, device=torch.cuda.get_device_name()),
                    )
                    if metadata.exists():
                        old = json.loads(metadata.read_text())
                        assert archive.exists() and all(old[key] == value for key, value in provenance.items())
                    else:
                        outcome = neural.train_one(spec, inputs_by_mode[mode], labels, mask, fold, out)
                        temporary = metadata.with_suffix(".tmp")
                        temporary.write_text(json.dumps(outcome | provenance, indent=2))
                        temporary.replace(metadata)
                    completed += 1
                    progress = output / "progress.tmp"
                    progress.write_text(f"{completed}\n")
                    progress.replace(output / "progress")
                    print(f"{completed}/104 {protocol} fold={fold_index} {arm} seed={seed}", flush=True)


if __name__ == "__main__":
    main()
