"""Fixed original-V1 spectral change experiments. Keep raw files in the usual data path."""
import argparse
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "2"

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal.windows import hann
from sklearn.ensemble import HistGradientBoostingClassifier

from event_diagnostics import BANDS, DATA, RATE, ROOT, read_night

sys.path.insert(0, str(ROOT / "src"))
from beacon.evaluation import CONFIG, run_experiment

MODEL = dict(learning_rate=.065, max_iter=200, max_leaf_nodes=31, min_samples_leaf=35,
             l2_regularization=3., max_bins=127, early_stopping=False, class_weight="balanced")
FREQUENCY = np.fft.rfftfreq(2 * RATE, 1 / RATE)
BAND_MASKS = [(FREQUENCY >= low) & (FREQUENCY < high) for low, high in BANDS]
PEAK_MASK = (FREQUENCY >= .5) & (FREQUENCY <= 30)
HALVES = (1, 2, 4)
REFERENCES = (2, 30, 3600, None)
VARIANTS = ("spectral_absolute", "spectral_change", "spectral_peaks", "spectral_change_no_ecg",
            "spectral_vote_1", "spectral_vote_3", "spectral_vote_5")


def past_mean(values, count):
    """Exclusive past mean; repeat the first window only at the start."""
    sums = np.concatenate((np.zeros_like(values[:1], dtype=np.float64),
                           np.cumsum(values, axis=0, dtype=np.float64)))
    i = np.arange(len(values))
    if count is None:
        return (sums[i] / np.maximum(i, 1)[:, None, None]).astype(np.float32)
    left = np.maximum(i - count, 0)
    padding = np.maximum(count - i, 0)[:, None, None] * values[0]
    return ((sums[i] - sums[left] + padding) / count).astype(np.float32)


def peak_bins(power):
    """Indices of up to five strict maxima, with a sentinel for absent peaks."""
    padded = np.pad(power, ((0, 0), (0, 0), (1, 1)), constant_values=-np.inf)
    peaks = (power > 0) & (power > padded[..., :-2]) & (power > padded[..., 2:])
    indices = np.argpartition(np.where(peaks, power, -np.inf), -5, axis=-1)[..., -5:]
    return np.where(np.take_along_axis(peaks, indices, axis=-1), indices, -10)


def peak_turnover(current, reference):
    valid = current >= 0
    near = np.abs(current[..., :, None] - reference[..., None, :]) <= 1
    matched = (near & (reference[..., None, :] >= 0)).any(axis=-1)
    return (valid & ~matched).sum(axis=-1) + (reference >= 0).sum(axis=-1) - (
        (near & valid[..., :, None]).any(axis=-2) & (reference >= 0)).sum(axis=-1)


def spectra(signal):
    """2-second FFT windows centered on each labelled second's midpoint."""
    n = signal.shape[1] // RATE
    offsets = np.arange(2 * RATE) - RATE // 2
    taper = hann(2 * RATE, sym=False)
    bands = np.empty((n, 12, len(BANDS)), np.float32)
    peaks = np.empty((n, 12, PEAK_MASK.sum()), np.float32)
    for start in range(0, n, 512):
        end = min(n, start + 512)
        indices = np.clip(np.arange(start, end)[:, None] * RATE + offsets, 0, n * RATE - 1)
        windows = signal[:, indices].transpose(1, 0, 2)
        centered = windows - windows.mean(axis=-1, keepdims=True)
        psd = abs(np.fft.rfft(centered * taper)) ** 2
        bands[start:end] = np.stack([psd[..., mask].mean(axis=-1) for mask in BAND_MASKS], axis=-1)
        peaks[start:end] = psd[..., PEAK_MASK]
    return bands, peaks


def make_features(signal, variant, ecg_index):
    bands, powers = spectra(signal)
    log_power = 10 * np.log10(np.maximum(bands, np.finfo(np.float32).tiny))
    n = len(log_power)
    if variant == "spectral_absolute":
        return log_power.reshape(n, -1)
    deltas = []
    for half in HALVES:
        before = past_mean(log_power, half)
        after = past_mean(log_power[::-1], half)[::-1]
        deltas.append(after - before)
    if variant.startswith("spectral_vote_"):
        changes = (abs(deltas[1]) >= 3).sum(axis=-1)
        count = np.sort(changes, axis=1)[:, -int(variant.rsplit("_", 1)[1])]
        onset_evidence = (count >= 2).astype(np.float32) * (count / len(BANDS))
        return uniform_filter1d(onset_evidence, size=5, mode="nearest")[:, None]
    pieces = [log_power, *deltas]
    if variant == "spectral_change_no_ecg":
        keep = np.arange(12) != ecg_index
        pieces = [piece[:, keep] for piece in pieces]
    result = [piece.reshape(n, -1) for piece in pieces]
    if variant == "spectral_peaks":
        current = peak_bins(powers)
        result.extend(peak_turnover(current, peak_bins(past_mean(powers, duration)))
                      for duration in REFERENCES)
    return np.column_stack(result)


class Vote:
    """Calibration-only reference compatible with the shared evaluator."""
    def fit(self, x, y):
        return self

    def predict_proba(self, x):
        return np.column_stack((1 - x[:, 0], x[:, 0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variants", nargs="*", default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/spectral-change")
    args = parser.parse_args()
    variants = args.variants or VARIANTS
    if set(variants) - set(VARIANTS):
        parser.error(f"variants must be selected from {', '.join(VARIANTS)}")
    args.output.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    metadata = pd.read_csv(DATA / "channels.csv")
    ecg_index, = metadata.loc[metadata.type == "ecg", "index"].tolist()
    common = dict(bands_hz=BANDS, spectrum="centered 2s Hann, nearest nightly edges", past_future_s=HALVES,
                  peak_reference_s=REFERENCES, peak_match_hz=.5, vote_smooth_s=5, vote_min_bands=2,
                  vote_change_db=3, offline=True, threads=2, versions={
                      p: version(p) for p in ("numpy", "scipy", "pandas", "scikit-learn")},
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  protocol_sha256=hashlib.sha256((ROOT / "configs/cv.json").read_bytes()).hexdigest(),
                  seeds=[CONFIG["seed"] + fold["fold"] for fold in CONFIG["folds"]])
    for variant in variants:
        def features(record):
            _, signal = read_night(DATA, record)
            return make_features(signal, variant, ecg_index)

        def builder(seed):
            if variant.startswith("spectral_vote_"):
                return Vote()
            return HistGradientBoostingClassifier(random_state=seed, **MODEL)

        params = {**common, "variant": variant,
                  "model": "nontrained vote" if variant.startswith("spectral_vote_") else MODEL}
        run_experiment(variant, features, builder, params, args.output)


if __name__ == "__main__":
    main()
