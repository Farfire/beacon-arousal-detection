"""Bounded temporal neural models (BiTCN & BiGRU) on multiscale V1 features.

Preserves exact V1 configs/cv.json whole-night splits, 60,000 uniformly sampled
fit targets per fold, calibration-only 201-quantile cutoffs (>=), and 2 CPU threads.
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '2'

from pathlib import Path
import hashlib
import json
import platform
import resource
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[1]
MAIN_ROOT = ROOT.parent.parent if ROOT.parent.name == '.worktrees' else ROOT
DATA = MAIN_ROOT / 'beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data'
sys.path.insert(0, str(ROOT / 'src'))

import catboost
import numpy as np
import pandas as pd
import scipy
from scipy.fft import rfft, rfftfreq
from scipy.ndimage import uniform_filter1d
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
import torch.nn as nn

torch.set_num_threads(2)

CONFIG_PATH = ROOT / 'configs' / 'cv.json'
CONFIG = json.loads(CONFIG_PATH.read_text())
PROTOCOL_SHA256 = hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()

OUT = ROOT / 'reports' / 'regularized_temporal'
CACHE = OUT / 'cache'
CACHE.mkdir(parents=True, exist_ok=True)

BANDS = [(0.5, 4), (4, 8), (8, 12), (12, 16), (16, 30), (30, 45)]
WINDOWS = (5, 15, 30, 60)
CHUNK_LEN = 512
HALO = 64

HGB_PARAMS = dict(
    loss='log_loss', learning_rate=0.065, max_iter=200, max_leaf_nodes=31,
    min_samples_leaf=35, l2_regularization=3.0, max_bins=127,
    early_stopping=False, class_weight='balanced',
)
CATBOOST_PARAMS = dict(
    iterations=600, depth=6, learning_rate=0.06, loss_function='Logloss',
    auto_class_weights='Balanced', l2_leaf_reg=3.0, thread_count=2,
    verbose=False, allow_writing_files=False, task_type='CPU',
)


def load_y(record: int) -> np.ndarray:
    return np.load(DATA / f'target_{record}.npy').astype(np.int8)


def metrics(y: np.ndarray, pred: np.ndarray, score: np.ndarray | None = None) -> dict:
    from sklearn.metrics import precision_score, recall_score, average_precision_score
    res = {
        'f1': float(f1_score(y, pred, zero_division=0)),
        'precision': float(precision_score(y, pred, zero_division=0)),
        'recall': float(recall_score(y, pred, zero_division=0)),
        'seconds': int(len(y)),
        'positive_seconds': int(y.sum()),
        'predicted_positive_seconds': int(pred.sum()),
    }
    if score is not None:
        res['average_precision'] = float(average_precision_score(y, score))
    return res


def calibrate(y: np.ndarray, score: np.ndarray) -> float:
    candidates = np.unique(np.quantile(score, np.linspace(0, 1, 201)))
    scores = [f1_score(y, score >= t, zero_division=0) for t in candidates]
    return float(candidates[int(np.argmax(scores))])


def enriched_base(record: int) -> np.ndarray:
    path = CACHE / f'enriched_v1_{record}_0.npy'
    if path.exists():
        return np.load(path)
    signal = np.load(DATA / f'signal_{record}.npy', mmap_mode='r')
    n_seconds = signal.shape[1] // 250
    taper = np.hanning(250).astype(np.float32)
    freqs = rfftfreq(250, 1 / 250)
    rows = []
    for ch in signal:
        windows = ch[:n_seconds * 250].reshape(n_seconds, 250)
        centered = windows - windows.mean(axis=1, keepdims=True)
        power = np.abs(rfft(centered * taper, axis=1, workers=1)) ** 2
        total = power[:, (freqs >= 0.5) & (freqs < 45)].sum(axis=1) + 1e-12
        rows.extend([
            np.log1p(windows.std(axis=1)),
            np.log1p(np.sqrt(np.square(windows).mean(axis=1))),
            np.log1p(np.ptp(windows, axis=1)),
            np.log1p(np.abs(np.diff(windows, axis=1)).mean(axis=1)),
        ])
        rows.extend([
            np.log10(power[:, (freqs >= lo) & (freqs < hi)].sum(axis=1) / total + 1e-6)
            for lo, hi in BANDS
        ])
    current = np.column_stack(rows).astype(np.float32)
    hypno = pd.read_csv(DATA / 'hypnograms.csv')
    night = hypno[hypno.record == record].sort_values('start_s')
    starts = night.start_s.to_numpy()
    idx = np.maximum(np.searchsorted(starts, np.arange(n_seconds), side='right') - 1, 0)
    stages = night.stage.to_numpy()[idx]
    stage_columns = np.column_stack([stages == s for s in [-1, 0, 1, 2, 3, 4]]).astype(np.float32)
    result = np.column_stack([current, stage_columns]).astype(np.float32)
    assert result.shape == (n_seconds, 126) and np.isfinite(result).all()
    np.save(path, result)
    print(f'Built enriched_v1 record {record}: {result.shape}', flush=True)
    return result


def robust_night(x: np.ndarray) -> np.ndarray:
    med = np.median(x, axis=0)
    lo, hi = np.quantile(x, [0.25, 0.75], axis=0)
    scale = np.maximum(hi - lo, 0.05)
    return np.clip((x - med) / scale, -12.0, 12.0).astype(np.float32)


def exclusive_past(x: np.ndarray, seconds: int) -> np.ndarray:
    pad = np.concatenate([np.repeat(x[:1], seconds, axis=0), x])
    cs = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(pad, axis=0, dtype=np.float64)])
    return ((cs[seconds:-1] - cs[:-seconds - 1]) / seconds).astype(np.float32)


def grouped(x: np.ndarray) -> np.ndarray:
    v = x.reshape(len(x), 12, 10)
    return np.column_stack([
        v[:, :8, :].mean(axis=1),
        v[:, 8:10, 0].mean(axis=1),
        v[:, 8:10, 3].mean(axis=1),
        v[:, 10, :4],
    ]).astype(np.float32)


def load_multiscale(record: int, variant: str) -> np.ndarray:
    assert variant in ('combined', 'normalized')
    path = CACHE / f'multiscale_v1_{record}_{variant}.npy'
    if path.exists():
        return np.load(path)
    base = enriched_base(record)
    raw = base[:, :120]
    norm = robust_night(raw)
    group = grouped(norm)
    pieces = [norm, base[:, 120:126]]
    if variant == 'combined':
        pieces.append(raw)
    for seconds in WINDOWS:
        past = exclusive_past(group, seconds)
        future = exclusive_past(group[::-1], seconds)[::-1]
        pieces.extend([past, future, group - past, group - future])
    result = np.column_stack(pieces).astype(np.float32)
    expected_cols = 502 if variant == 'combined' else 382
    assert result.shape == (len(base), expected_cols) and np.isfinite(result).all()
    np.save(path, result)
    print(f'Built multiscale_v1 {variant} record {record}: {result.shape}', flush=True)
    return result


class ChannelLayerNorm(nn.Module):
    """Per-timestep LayerNorm across channels (invariant to sequence length T)."""
    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class ResidualDilatedBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=dilation, padding='same'),
            ChannelLayerNorm(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=dilation, padding='same'),
            ChannelLayerNorm(channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class BiTCN(nn.Module):
    def __init__(self, in_features: int, hidden: int = 64, kernel_size: int = 5,
                 dilations: tuple[int, ...] = (1, 2, 4, 8), dropout: float = 0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_features, hidden, kernel_size=1),
            ChannelLayerNorm(hidden),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(*[
            ResidualDilatedBlock(hidden, kernel_size=kernel_size, dilation=d, dropout=dropout)
            for d in dilations
        ])
        self.head = nn.Conv1d(hidden, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) -> (B, C, T) -> logits (B, T)
        h = x.transpose(1, 2)
        h = self.stem(h)
        h = self.blocks(h)
        return self.head(h).squeeze(1)


class BiGRU(nn.Module):
    def __init__(self, in_features: int, proj_dim: int = 64, hidden: int = 48,
                 num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_features, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.rnn = nn.GRU(
            input_size=proj_dim,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h, _ = self.rnn(h)
        return self.head(h).squeeze(-1)


def build_chunks(x_nights: list[np.ndarray], y_nights: list[np.ndarray],
                 mask_nights: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partition each fit night independently into 512s core chunks with 64s edge halo."""
    xs, ys, ms = [], [], []
    for xr, yr, mr in zip(x_nights, y_nights, mask_nights):
        T = len(xr)
        n_chunks = (T + CHUNK_LEN - 1) // CHUNK_LEN
        padded_len = n_chunks * CHUNK_LEN
        pad_right = padded_len - T
        if pad_right > 0:
            xr_pad = np.pad(xr, ((0, pad_right), (0, 0)), mode='edge')
            yr_pad = np.pad(yr, (0, pad_right), mode='constant', constant_values=0)
            mr_pad = np.pad(mr, (0, pad_right), mode='constant', constant_values=False)
        else:
            xr_pad, yr_pad, mr_pad = xr, yr, mr
        xr_halo = np.pad(xr_pad, ((HALO, HALO), (0, 0)), mode='edge')
        for c in range(n_chunks):
            s = c * CHUNK_LEN
            e = s + CHUNK_LEN
            m_chunk = mr_pad[s:e]
            if not m_chunk.any():
                continue
            xs.append(xr_halo[s:e + 2 * HALO])
            ys.append(yr_pad[s:e].astype(np.float32))
            ms.append(m_chunk.astype(np.float32))
    return np.stack(xs, axis=0), np.stack(ys, axis=0), np.stack(ms, axis=0)


def score_full_night_neural(model: nn.Module, scaler: StandardScaler, x_raw: np.ndarray) -> np.ndarray:
    x_scaled = np.clip(scaler.transform(x_raw), -8.0, 8.0).astype(np.float32)
    x_pad = np.pad(x_scaled, ((HALO, HALO), (0, 0)), mode='edge')
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(x_pad[None, :, :]))[0, HALO:HALO + len(x_raw)]
        probs = torch.sigmoid(logits).cpu().numpy().astype(np.float64)
    assert len(probs) == len(x_raw) and np.isfinite(probs).all()
    return probs


def sample_fold_indices(y_dict: dict[int, np.ndarray], fold: dict) -> tuple[np.ndarray, np.ndarray, str]:
    seed = CONFIG['seed'] + fold['fold']
    rng = np.random.default_rng(seed)
    Y_cat = np.concatenate([y_dict[r] for r in fold['fit']])
    idx = rng.choice(len(Y_cat), size=min(len(Y_cat), CONFIG['max_fit_seconds']), replace=False)
    idx_sha = hashlib.sha256(np.ascontiguousarray(idx, dtype=np.int64).tobytes()).hexdigest()
    return Y_cat, idx, idx_sha


def versions_dict() -> dict:
    return {
        'python': platform.python_version(),
        'numpy': np.__version__,
        'scipy': scipy.__version__,
        'sklearn': sklearn.__version__,
        'catboost': catboost.__version__,
        'torch': torch.__version__,
    }


def save_score_bank(name: str, fold_scores: dict[int, dict[int, np.ndarray]]) -> None:
    flat = {f'f{f}_r{r}': arr for f, rmap in fold_scores.items() for r, arr in rmap.items()}
    np.savez_compressed(CACHE / f'{name}_scores.npz', **flat)


def load_score_bank(name: str) -> dict[int, dict[int, np.ndarray]]:
    data = np.load(CACHE / f'{name}_scores.npz')
    out: dict[int, dict[int, np.ndarray]] = {0: {}, 1: {}, 2: {}}
    for k in data.files:
        f_str, r_str = k.split('_')
        out[int(f_str[1:])][int(r_str[1:])] = data[k]
    return out


def finalize_from_scores(name: str, fold_scores: dict[int, dict[int, np.ndarray]],
                         y_dict: dict[int, np.ndarray], params: dict,
                         extra_fold_info: list[dict], started: float,
                         feature_count: int, captured_warnings: list[str],
                         temperature_scale: bool = False) -> dict:
    frames = []
    folds = []
    for fold, extra in zip(CONFIG['folds'], extra_fold_info):
        f_idx = fold['fold']
        cal_s = np.concatenate([fold_scores[f_idx][r] for r in fold['calibration']])
        cal_y = np.concatenate([y_dict[r] for r in fold['calibration']])
        temperature = 1.0
        if temperature_scale:
            from scipy.optimize import minimize_scalar
            eps = 1e-7
            cal_logits = np.log(np.clip(cal_s, eps, 1-eps) / (1-np.clip(cal_s, eps, 1-eps)))
            def nll(log_t):
                z = cal_logits / np.exp(log_t)
                return float(np.mean(np.logaddexp(0.0, z) - cal_y * z))
            temperature = float(np.exp(minimize_scalar(nll, bounds=(-4, 4), method='bounded').x))
            for r in fold['calibration'] + fold['validation']:
                p = np.clip(fold_scores[f_idx][r], eps, 1-eps)
                z = np.log(p / (1-p)) / temperature
                fold_scores[f_idx][r] = (1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))).astype(np.float64)
            cal_s = np.concatenate([fold_scores[f_idx][r] for r in fold['calibration']])
        threshold = calibrate(cal_y, cal_s)
        extra['temperature'] = temperature
        cal_f1 = float(f1_score(cal_y, cal_s >= threshold, zero_division=0))

        # Diagnostic calibration thirds (descriptive only, never used for selection)
        thirds = []
        cal_n = len(cal_y)
        for t_i in range(3):
            a = (cal_n * t_i) // 3
            b = (cal_n * (t_i + 1)) // 3
            thirds.append(float(f1_score(cal_y[a:b], cal_s[a:b] >= threshold, zero_division=0)))

        fold_frames = []
        for r in fold['validation']:
            s = fold_scores[f_idx][r]
            pred = (s >= threshold).astype(np.int8)
            fr = pd.DataFrame({
                'record': r, 'second': np.arange(len(s)), 'fold': f_idx,
                'target': y_dict[r], 'score': s, 'prediction': pred, 'threshold': threshold,
            })
            frames.append(fr)
            fold_frames.append(fr)
        ff = pd.concat(fold_frames, ignore_index=True)
        folds.append({
            **fold,
            **extra,
            'threshold': threshold,
            'calibration_f1': cal_f1,
            'calibration_thirds_f1_diagnostic': thirds,
            **metrics(ff.target.to_numpy(), ff.prediction.to_numpy(), ff.score.to_numpy()),
        })

    frame = pd.concat(frames, ignore_index=True).sort_values(['record', 'second'])
    assert len(frame) == 281520 and not frame.duplicated(['record', 'second']).any()
    frame.to_csv(OUT / f'{name}_predictions.csv', index=False)

    result = {
        'name': name,
        'status': 'complete',
        'protocol': CONFIG,
        'protocol_sha256': PROTOCOL_SHA256,
        'feature_count': feature_count,
        'params': params,
        'folds': folds,
        'pooled': metrics(frame.target.to_numpy(), frame.prediction.to_numpy(), frame.score.to_numpy()),
        'per_night': {
            str(r): metrics(f.target.to_numpy(), f.prediction.to_numpy(), f.score.to_numpy())
            for r, f in frame.groupby('record')
        },
        'elapsed_seconds': round(time.time() - started, 2),
        'warnings': captured_warnings,
        'versions': versions_dict(),
        'resource': {
            'cpu_threads': 2,
            'device': 'cpu',
            'max_rss_bytes_macos': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (OUT / f'{name}.json').write_text(json.dumps(result, indent=2) + '\n')
    save_score_bank(name, fold_scores)
    print(f'COMPLETE {name}: pooled F1={result["pooled"]["f1"]:.6f} '
          f'P={result["pooled"]["precision"]:.6f} R={result["pooled"]["recall"]:.6f} '
          f'folds={[round(f["f1"], 6) for f in folds]} ({result["elapsed_seconds"]}s)', flush=True)
    return result


def run_tree_control(name: str, kind: str, x_dict: dict[int, np.ndarray],
                     y_dict: dict[int, np.ndarray]) -> dict:
    started = time.time()
    fold_scores: dict[int, dict[int, np.ndarray]] = {0: {}, 1: {}, 2: {}}
    extra_fold_info = []
    captured: list[str] = []

    with warnings.catch_warnings(record=True) as wlist, threadpool_limits(limits=2):
        warnings.simplefilter('always')
        for fold in CONFIG['folds']:
            tick = time.time()
            f_idx = fold['fold']
            seed = CONFIG['seed'] + f_idx
            X_cat = np.concatenate([x_dict[r] for r in fold['fit']])
            Y_cat, idx, idx_sha = sample_fold_indices(y_dict, fold)
            if kind == 'hgb':
                model = HistGradientBoostingClassifier(**HGB_PARAMS, random_state=seed)
                model.fit(X_cat[idx], Y_cat[idx])
                resolved = model.get_params()
            elif kind == 'catboost':
                model = catboost.CatBoostClassifier(**CATBOOST_PARAMS, random_seed=seed)
                model.fit(X_cat[idx], Y_cat[idx])
                resolved = model.get_all_params()
            else:
                raise ValueError(kind)

            for r in fold['calibration'] + fold['validation']:
                raw_p = model.predict_proba(x_dict[r])[:, 1]
                fold_scores[f_idx][r] = uniform_filter1d(raw_p, size=5, mode='nearest').astype(np.float64)

            extra_fold_info.append({
                'seed': seed,
                'fit_sample_seconds': int(len(idx)),
                'fit_positive_seconds': int(Y_cat[idx].sum()),
                'fit_sample_idx_sha256': idx_sha,
                'elapsed_seconds': round(time.time() - tick, 2),
            })
        captured = [f'{w.category.__name__}: {w.message}' for w in wlist]

    params = {
        'feature_version': 'multiscale_v1_combined',
        'smoothing_seconds': 5,
        'model': HGB_PARAMS if kind == 'hgb' else CATBOOST_PARAMS,
        'resolved_params_last_fold': {k: (v if isinstance(v, (int, float, str, bool, type(None), list, dict)) else str(v))
                                      for k, v in resolved.items()},
    }
    return finalize_from_scores(name, fold_scores, y_dict, params, extra_fold_info, started, 502, captured)


def run_neural_model(name: str, arch: str, feature_variant: str,
                     x_dict: dict[int, np.ndarray], y_dict: dict[int, np.ndarray],
                     epochs: int = 25, batch_size: int = 16, lr: float = 1e-3,
                     weight_decay: float = 1e-2, hidden: int = 32, dropout: float = 0.35,
                     temperature_scale: bool = False) -> dict:
    started = time.time()
    fold_scores: dict[int, dict[int, np.ndarray]] = {0: {}, 1: {}, 2: {}}
    extra_fold_info = []
    captured: list[str] = []
    in_features = x_dict[0].shape[1]

    with warnings.catch_warnings(record=True) as wlist, threadpool_limits(limits=2):
        warnings.simplefilter('always')
        for fold in CONFIG['folds']:
            tick = time.time()
            f_idx = fold['fold']
            seed = CONFIG['seed'] + f_idx
            torch.manual_seed(seed)
            np.random.seed(seed)

            X_cat = np.concatenate([x_dict[r] for r in fold['fit']])
            Y_cat, idx, idx_sha = sample_fold_indices(y_dict, fold)
            scaler = StandardScaler().fit(X_cat[idx])

            # Map exact V1 sampled indices back to each fit night's boolean mask
            offsets = np.cumsum([0] + [len(x_dict[r]) for r in fold['fit']])
            x_nights, y_nights, mask_nights = [], [], []
            for i, r in enumerate(fold['fit']):
                xr = np.clip(scaler.transform(x_dict[r]), -8.0, 8.0).astype(np.float32)
                mr = np.zeros(len(xr), dtype=bool)
                local_idx = idx[(idx >= offsets[i]) & (idx < offsets[i + 1])] - offsets[i]
                mr[local_idx] = True
                x_nights.append(xr)
                y_nights.append(y_dict[r])
                mask_nights.append(mr)

            assert sum(int(m.sum()) for m in mask_nights) == len(idx)
            chunks_x, chunks_y, chunks_m = build_chunks(x_nights, y_nights, mask_nights)
            assert int(chunks_m.sum()) == len(idx)

            tx = torch.from_numpy(chunks_x)
            ty = torch.from_numpy(chunks_y)
            tm = torch.from_numpy(chunks_m)

            if arch == 'bitcn':
                model: nn.Module = BiTCN(in_features=in_features, hidden=hidden, kernel_size=5,
                                         dilations=(1, 2, 4, 8), dropout=dropout)
            elif arch == 'bigru':
                model = BiGRU(in_features=in_features, proj_dim=hidden, hidden=hidden,
                              num_layers=2, dropout=dropout)
            else:
                raise ValueError(arch)

            pos = int(Y_cat[idx].sum())
            loss_fn = nn.BCEWithLogitsLoss(reduction='none')
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

            gen = torch.Generator().manual_seed(seed)
            epoch_losses = []
            for ep in range(epochs):
                model.train()
                perm = torch.randperm(len(tx), generator=gen)
                ep_loss_sum = 0.0
                ep_count = 0.0
                for b_idx in perm.split(batch_size):
                    bx = tx[b_idx]
                    by = ty[b_idx]
                    bm = tm[b_idx]
                    opt.zero_grad()
                    logits = model(bx)[:, HALO:HALO + CHUNK_LEN]
                    per_sec = loss_fn(logits, by)
                    loss = (per_sec * bm).sum() / bm.sum().clamp_min(1.0)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                    ep_loss_sum += float((per_sec.detach() * bm).sum())
                    ep_count += float(bm.sum())
                sched.step()
                epoch_losses.append(ep_loss_sum / max(ep_count, 1.0))
                if ep == 0 or (ep + 1) % 5 == 0 or ep == epochs - 1:
                    print(f'  {name} fold={f_idx} ep={ep+1}/{epochs} loss={epoch_losses[-1]:.4f} '
                          f'elapsed={time.time()-tick:.1f}s', flush=True)

            for r in fold['calibration'] + fold['validation']:
                fold_scores[f_idx][r] = score_full_night_neural(model, scaler, x_dict[r])

            torch.save({
                'state_dict': model.state_dict(),
                'scaler_mean': scaler.mean_,
                'scaler_scale': scaler.scale_,
                'seed': seed,
                'arch': arch,
                'in_features': in_features,
            }, CACHE / f'{name}_fold{f_idx}.pt')

            extra_fold_info.append({
                'seed': seed,
                'fit_sample_seconds': int(len(idx)),
                'fit_positive_seconds': pos,
                'positive_weight': 1.0,
                'fit_sample_idx_sha256': idx_sha,
                'train_chunks': int(len(tx)),
                'parameter_count': int(sum(p.numel() for p in model.parameters())),
                'epoch_losses': [round(v, 6) for v in epoch_losses],
                'elapsed_seconds': round(time.time() - tick, 2),
            })
        captured = [f'{w.category.__name__}: {w.message}' for w in wlist]

    params = {
        'feature_version': f'multiscale_v1_{feature_variant}',
        'arch': arch,
        'in_features': in_features,
        'scaler': 'StandardScaler fit on fold 60k sampled fit rows only; clipped [-8, 8]',
        'chunk_len': CHUNK_LEN,
        'halo': HALO,
        'masked_supervision': 'unweighted BCEWithLogitsLoss evaluated strictly on V1 60k sampled fit indices',
        'epochs': epochs,
        'hidden_width': hidden,
        'dropout': dropout,
        'temperature_scaling': temperature_scale,
        'batch_size': batch_size,
        'optimizer': 'AdamW',
        'lr': lr,
        'weight_decay': weight_decay,
        'scheduler': f'CosineAnnealingLR(T_max={epochs}, eta_min=1e-5)',
        'grad_clip_norm': 5.0,
        'early_stopping': False,
        'prediction_smoothing': 'none',
    }
    return finalize_from_scores(name, fold_scores, y_dict, params, extra_fold_info, started, in_features, captured, temperature_scale=temperature_scale)


def run_blend(name: str, src_a: str, src_b: str, y_dict: dict[int, np.ndarray],
              feature_count: int) -> dict:
    started = time.time()
    sa = load_score_bank(src_a)
    sb = load_score_bank(src_b)
    fold_scores: dict[int, dict[int, np.ndarray]] = {0: {}, 1: {}, 2: {}}
    extra_fold_info = []
    for fold in CONFIG['folds']:
        f_idx = fold['fold']
        for r in fold['calibration'] + fold['validation']:
            fold_scores[f_idx][r] = 0.5 * sa[f_idx][r] + 0.5 * sb[f_idx][r]
        extra_fold_info.append({'components': [src_a, src_b], 'weights': [0.5, 0.5]})
    params = {'blend_type': 'fixed_equal_weight_probability_average', 'components': [src_a, src_b], 'weights': [0.5, 0.5]}
    return finalize_from_scores(name, fold_scores, y_dict, params, extra_fold_info, started, feature_count, [])


def main() -> None:
    targets = set(sys.argv[1:])
    y_dict = {r: load_y(r) for r in range(10)}
    x_comb = {r: load_multiscale(r, 'combined') for r in range(10)}
    x_norm = {r: load_multiscale(r, 'normalized') for r in range(10)}

    def want(name: str) -> bool:
        return (not targets) or (name in targets)

    if want('control_hgb_multiscale_smooth5'):
        run_tree_control('control_hgb_multiscale_smooth5', 'hgb', x_comb, y_dict)
    if want('control_catboost_depth6'):
        run_tree_control('control_catboost_depth6', 'catboost', x_comb, y_dict)
    if want('control_ensemble_hgb_catboost'):
        run_blend('control_ensemble_hgb_catboost', 'control_hgb_multiscale_smooth5', 'control_catboost_depth6', y_dict, 502)

    if want('bitcn_regularized_raw'):
        run_neural_model('bitcn_regularized_raw', 'bitcn', 'combined', x_comb, y_dict, epochs=7, hidden=32, dropout=0.35)
    if want('bitcn_regularized_temp'):
        run_neural_model('bitcn_regularized_temp', 'bitcn', 'combined', x_comb, y_dict, epochs=7, hidden=32, dropout=0.35, temperature_scale=True)
    if want('bitcn_multiscale_502'):
        run_neural_model('bitcn_multiscale_502', 'bitcn', 'combined', x_comb, y_dict)
    if want('bitcn_multiscale_382_norm'):
        run_neural_model('bitcn_multiscale_382_norm', 'bitcn', 'normalized', x_norm, y_dict)
    if want('bigru_multiscale_502'):
        run_neural_model('bigru_multiscale_502', 'bigru', 'combined', x_comb, y_dict)

    if want('blend_champ_regularized_temp'):
        run_blend('blend_champ_regularized_temp', 'control_ensemble_hgb_catboost', 'bitcn_regularized_temp', y_dict, 502)

    if want('blend_hgb_bitcn502'):
        run_blend('blend_hgb_bitcn502', 'control_hgb_multiscale_smooth5', 'bitcn_multiscale_502', y_dict, 502)
    if want('blend_hgb_bitcn382'):
        run_blend('blend_hgb_bitcn382', 'control_hgb_multiscale_smooth5', 'bitcn_multiscale_382_norm', y_dict, 502)
    if want('blend_hgb_bigru502'):
        run_blend('blend_hgb_bigru502', 'control_hgb_multiscale_smooth5', 'bigru_multiscale_502', y_dict, 502)
    if want('blend_champ_bitcn502'):
        run_blend('blend_champ_bitcn502', 'control_ensemble_hgb_catboost', 'bitcn_multiscale_502', y_dict, 502)
    if want('blend_champ_bigru502'):
        run_blend('blend_champ_bigru502', 'control_ensemble_hgb_catboost', 'bigru_multiscale_502', y_dict, 502)


if __name__ == '__main__':
    main()
