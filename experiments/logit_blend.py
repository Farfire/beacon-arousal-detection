"""Fit-night-standardized logit blending with moderate-schedule temporal models.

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
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
import torch.nn as nn

torch.set_num_threads(2)

CONFIG_PATH = ROOT / 'configs' / 'cv.json'
CONFIG = json.loads(CONFIG_PATH.read_text())
PROTOCOL_SHA256 = hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()
SCRIPT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

OUT = ROOT / 'reports' / 'logit_blend'
CACHE = OUT / 'cache'
CACHE.mkdir(parents=True, exist_ok=True)

BANDS = [(0.5, 4), (4, 8), (8, 12), (12, 16), (16, 30), (30, 45)]
WINDOWS = (5, 15, 30, 60)
CHUNK_LEN = 512
HALO = 64
LOGIT_EPS = 1e-6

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


def prob_to_logit(p: np.ndarray, eps: float = LOGIT_EPS) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def metrics(y: np.ndarray, pred: np.ndarray, score: np.ndarray | None = None) -> dict:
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


def load_multiscale(record: int) -> np.ndarray:
    path = CACHE / f'multiscale_v1_{record}_combined.npy'
    if path.exists():
        return np.load(path)
    base = enriched_base(record)
    raw = base[:, :120]
    norm = robust_night(raw)
    group = grouped(norm)
    pieces = [norm, base[:, 120:126], raw]
    for seconds in WINDOWS:
        past = exclusive_past(group, seconds)
        future = exclusive_past(group[::-1], seconds)[::-1]
        pieces.extend([past, future, group - past, group - future])
    result = np.column_stack(pieces).astype(np.float32)
    assert result.shape == (len(base), 502) and np.isfinite(result).all()
    np.save(path, result)
    print(f'Built multiscale_v1 combined record {record}: {result.shape}', flush=True)
    return result


class ChannelLayerNorm(nn.Module):
    """Per-timestep LayerNorm across channels (invariant to sequence length T)."""
    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
    def __init__(self, in_features: int, width: int = 64, kernel_size: int = 5,
                 dilations: tuple[int, ...] = (1, 2, 4, 8), dropout: float = 0.25):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_features, width, kernel_size=1),
            ChannelLayerNorm(width),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            *[ResidualDilatedBlock(width, kernel_size, d, dropout) for d in dilations]
        )
        self.head = nn.Conv1d(width, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.transpose(1, 2)
        h = self.stem(h)
        h = self.blocks(h)
        return self.head(h).squeeze(1)


class BiGRU(nn.Module):
    def __init__(self, in_features: int, proj_dim: int = 64, hidden: int = 48,
                 num_layers: int = 2, dropout: float = 0.25):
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


def score_full_night_neural_logits(model: nn.Module, scaler: StandardScaler, x_raw: np.ndarray) -> np.ndarray:
    x_scaled = np.clip(scaler.transform(x_raw), -8.0, 8.0).astype(np.float32)
    x_pad = np.pad(x_scaled, ((HALO, HALO), (0, 0)), mode='edge')
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(x_pad[None, :, :]))[0, HALO:HALO + len(x_raw)]
        out = logits.cpu().numpy().astype(np.float64)
    assert len(out) == len(x_raw) and np.isfinite(out).all()
    return out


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


def save_bank(filename: str, fold_arrays: dict[int, dict[int, np.ndarray]]) -> None:
    flat = {f'f{f}_r{r}': arr for f, rmap in fold_arrays.items() for r, arr in rmap.items()}
    np.savez_compressed(CACHE / filename, **flat)


def load_bank(filename: str) -> dict[int, dict[int, np.ndarray]]:
    data = np.load(CACHE / filename)
    out: dict[int, dict[int, np.ndarray]] = {0: {}, 1: {}, 2: {}}
    for k in data.files:
        f_str, r_str = k.split('_')
        out[int(f_str[1:])][int(r_str[1:])] = data[k]
    return out


def finalize_from_scores(name: str, fold_scores: dict[int, dict[int, np.ndarray]],
                         y_dict: dict[int, np.ndarray], params: dict,
                         extra_fold_info: list[dict], started: float,
                         feature_count: int, captured_warnings: list[str]) -> dict:
    frames = []
    folds = []
    for fold, extra in zip(CONFIG['folds'], extra_fold_info):
        f_idx = fold['fold']
        cal_s = np.concatenate([fold_scores[f_idx][r] for r in fold['calibration']])
        cal_y = np.concatenate([y_dict[r] for r in fold['calibration']])
        threshold = calibrate(cal_y, cal_s)
        cal_f1 = float(f1_score(cal_y, cal_s >= threshold, zero_division=0))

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
    pred_path = OUT / f'{name}_predictions.csv'
    frame.to_csv(pred_path, index=False)

    result = {
        'name': name,
        'status': 'complete',
        'protocol': CONFIG,
        'protocol_sha256': PROTOCOL_SHA256,
        'script_sha256': SCRIPT_SHA256,
        'feature_count': feature_count,
        'params': params,
        'folds': folds,
        'pooled': metrics(frame.target.to_numpy(), frame.prediction.to_numpy(), frame.score.to_numpy()),
        'per_night': {
            str(r): metrics(g.target.to_numpy(), g.prediction.to_numpy(), g.score.to_numpy())
            for r, g in frame.groupby('record')
        },
        'runtime_seconds': round(time.time() - started, 2),
        'warnings': captured_warnings,
        'versions': versions_dict(),
    }
    (OUT / f'{name}.json').write_text(json.dumps(result, indent=2))
    print(
        f"[DONE] {name}: pooled F1={result['pooled']['f1']:.6f} "
        f"P={result['pooled']['precision']:.6f} R={result['pooled']['recall']:.6f} "
        f"AP={result['pooled']['average_precision']:.6f} "
        f"folds={[round(f['f1'], 4) for f in folds]} "
        f"({result['runtime_seconds']}s)",
        flush=True,
    )
    return result


def run_hgb_control(x_dict: dict[int, np.ndarray], y_dict: dict[int, np.ndarray]) -> tuple[dict, dict[int, dict[int, np.ndarray]]]:
    started = time.time()
    fold_scores: dict[int, dict[int, np.ndarray]] = {0: {}, 1: {}, 2: {}}
    extra = []
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter('always')
        for fold in CONFIG['folds']:
            f_idx = fold['fold']
            seed = CONFIG['seed'] + f_idx
            X_cat = np.vstack([x_dict[r] for r in fold['fit']])
            Y_cat, idx, idx_sha = sample_fold_indices(y_dict, fold)
            model = HistGradientBoostingClassifier(random_state=seed, **HGB_PARAMS)
            with threadpool_limits(2):
                model.fit(X_cat[idx], Y_cat[idx])
                for r in fold['fit'] + fold['calibration'] + fold['validation']:
                    p = model.predict_proba(x_dict[r])[:, 1]
                    fold_scores[f_idx][r] = uniform_filter1d(p, size=5, mode='nearest').astype(np.float64)
            extra.append({
                'seed': seed,
                'fit_rows': int(len(idx)),
                'fit_positives': int(Y_cat[idx].sum()),
                'sample_idx_sha256': idx_sha,
            })
    save_bank('control_hgb_multiscale_smooth5_scores.npz', fold_scores)
    res = finalize_from_scores(
        'control_hgb_multiscale_smooth5', fold_scores, y_dict,
        {'model': 'HistGradientBoostingClassifier', **HGB_PARAMS, 'smooth': 5},
        extra, started, 502, [str(w.message) for w in wrec],
    )
    return res, fold_scores


def run_catboost_control(x_dict: dict[int, np.ndarray], y_dict: dict[int, np.ndarray]) -> tuple[dict, dict[int, dict[int, np.ndarray]]]:
    started = time.time()
    fold_scores: dict[int, dict[int, np.ndarray]] = {0: {}, 1: {}, 2: {}}
    extra = []
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter('always')
        for fold in CONFIG['folds']:
            f_idx = fold['fold']
            seed = CONFIG['seed'] + f_idx
            X_cat = np.vstack([x_dict[r] for r in fold['fit']])
            Y_cat, idx, idx_sha = sample_fold_indices(y_dict, fold)
            model = catboost.CatBoostClassifier(random_seed=seed, **CATBOOST_PARAMS)
            with threadpool_limits(2):
                model.fit(X_cat[idx], Y_cat[idx])
                for r in fold['fit'] + fold['calibration'] + fold['validation']:
                    p = model.predict_proba(x_dict[r])[:, 1]
                    fold_scores[f_idx][r] = uniform_filter1d(p, size=5, mode='nearest').astype(np.float64)
            extra.append({
                'seed': seed,
                'fit_rows': int(len(idx)),
                'fit_positives': int(Y_cat[idx].sum()),
                'sample_idx_sha256': idx_sha,
            })
    save_bank('control_catboost_depth6_scores.npz', fold_scores)
    res = finalize_from_scores(
        'control_catboost_depth6', fold_scores, y_dict,
        {'model': 'CatBoostClassifier', **CATBOOST_PARAMS, 'smooth': 5},
        extra, started, 502, [str(w.message) for w in wrec],
    )
    return res, fold_scores


def run_neural_model(name: str, arch: str, x_dict: dict[int, np.ndarray],
                     y_dict: dict[int, np.ndarray], epochs: int = 12,
                     dropout: float = 0.25, batch_size: int = 16,
                     lr: float = 1e-3, weight_decay: float = 1e-2) -> tuple[dict, dict[int, dict[int, np.ndarray]], dict[int, dict[int, np.ndarray]]]:
    started = time.time()
    fold_probs: dict[int, dict[int, np.ndarray]] = {0: {}, 1: {}, 2: {}}
    fold_logits: dict[int, dict[int, np.ndarray]] = {0: {}, 1: {}, 2: {}}
    extra = []
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter('always')
        for fold in CONFIG['folds']:
            f_idx = fold['fold']
            seed = CONFIG['seed'] + f_idx
            torch.manual_seed(seed)
            np.random.seed(seed)

            X_cat = np.vstack([x_dict[r] for r in fold['fit']])
            Y_cat, idx, idx_sha = sample_fold_indices(y_dict, fold)
            scaler = StandardScaler()
            scaler.fit(X_cat[idx])

            # Build boolean mask per fit night matching exact sampled indices
            mask_flat = np.zeros(len(Y_cat), dtype=bool)
            mask_flat[idx] = True
            x_nights, y_nights, m_nights = [], [], []
            offset = 0
            for r in fold['fit']:
                n = len(y_dict[r])
                xs = np.clip(scaler.transform(x_dict[r]), -8.0, 8.0).astype(np.float32)
                x_nights.append(xs)
                y_nights.append(y_dict[r])
                m_nights.append(mask_flat[offset:offset + n])
                offset += n
            assert offset == len(Y_cat)

            X_ch, Y_ch, M_ch = build_chunks(x_nights, y_nights, m_nights)
            assert int(M_ch.sum()) == len(idx)

            pos_count = float(Y_cat[idx].sum())
            neg_count = float(len(idx) - pos_count)
            pos_weight = neg_count / max(pos_count, 1.0)

            if arch == 'bitcn':
                model: nn.Module = BiTCN(in_features=502, width=64, kernel_size=5, dilations=(1, 2, 4, 8), dropout=dropout)
            elif arch == 'bigru':
                model = BiGRU(in_features=502, proj_dim=64, hidden=48, num_layers=2, dropout=dropout)
            else:
                raise ValueError(arch)

            n_params = int(sum(p.numel() for p in model.parameters()))
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
            criterion = nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor([pos_weight], dtype=torch.float32),
                reduction='none',
            )

            epoch_losses = []
            gen = torch.Generator().manual_seed(seed)
            n_chunks = len(X_ch)
            with threadpool_limits(2):
                model.train()
                for ep in range(epochs):
                    perm = torch.randperm(n_chunks, generator=gen).numpy()
                    total_loss = 0.0
                    total_mask = 0.0
                    for start in range(0, n_chunks, batch_size):
                        bi = perm[start:start + batch_size]
                        xb = torch.from_numpy(X_ch[bi])
                        yb = torch.from_numpy(Y_ch[bi])
                        mb = torch.from_numpy(M_ch[bi])
                        optimizer.zero_grad(set_to_none=True)
                        logits_all = model(xb)
                        logits_core = logits_all[:, HALO:HALO + CHUNK_LEN]
                        raw_loss = criterion(logits_core, yb) * mb
                        denom = mb.sum().clamp_min(1.0)
                        loss = raw_loss.sum() / denom
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                        optimizer.step()
                        total_loss += float(raw_loss.sum().item())
                        total_mask += float(denom.item())
                    scheduler.step()
                    epoch_losses.append(round(total_loss / max(total_mask, 1.0), 6))

                torch.save(model.state_dict(), CACHE / f'{name}_fold{f_idx}.pt')
                for r in fold['fit'] + fold['calibration'] + fold['validation']:
                    z = score_full_night_neural_logits(model, scaler, x_dict[r])
                    fold_logits[f_idx][r] = z
                    fold_probs[f_idx][r] = (1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))).astype(np.float64)

            print(
                f"  [{name}] fold {f_idx}: params={n_params} pos_w={pos_weight:.2f} "
                f"loss[0]={epoch_losses[0]:.4f} loss[-1]={epoch_losses[-1]:.4f}",
                flush=True,
            )
            extra.append({
                'seed': seed,
                'fit_rows': int(len(idx)),
                'fit_positives': int(Y_cat[idx].sum()),
                'sample_idx_sha256': idx_sha,
                'pos_weight': round(pos_weight, 6),
                'n_params': n_params,
                'epoch_losses': epoch_losses,
            })

    save_bank(f'{name}_logits.npz', fold_logits)
    save_bank(f'{name}_scores.npz', fold_probs)
    params = {
        'model': arch,
        'in_features': 502,
        'width_or_hidden': 64 if arch == 'bitcn' else 48,
        'dropout': dropout,
        'epochs': epochs,
        'batch_size': batch_size,
        'lr': lr,
        'weight_decay': weight_decay,
        'loss': 'masked_BCEWithLogitsLoss_pos_weight_neg_over_pos',
        'chunk_len': CHUNK_LEN,
        'halo': HALO,
        'norm': 'per_timestep_LayerNorm',
    }
    res = finalize_from_scores(
        name, fold_probs, y_dict, params, extra, started, 502, [str(w.message) for w in wrec],
    )
    return res, fold_probs, fold_logits


def run_prob_blend(name: str, bank_a: dict[int, dict[int, np.ndarray]],
                   bank_b: dict[int, dict[int, np.ndarray]],
                   comp_a: str, comp_b: str,
                   y_dict: dict[int, np.ndarray]) -> tuple[dict, dict[int, dict[int, np.ndarray]]]:
    started = time.time()
    fold_scores: dict[int, dict[int, np.ndarray]] = {0: {}, 1: {}, 2: {}}
    extra = []
    for fold in CONFIG['folds']:
        f_idx = fold['fold']
        for r in fold['fit'] + fold['calibration'] + fold['validation']:
            fold_scores[f_idx][r] = (0.5 * bank_a[f_idx][r] + 0.5 * bank_b[f_idx][r]).astype(np.float64)
        extra.append({'seed': CONFIG['seed'] + f_idx, 'components': [comp_a, comp_b], 'weights': [0.5, 0.5]})
    save_bank(f'{name}_scores.npz', fold_scores)
    res = finalize_from_scores(
        name, fold_scores, y_dict,
        {'fusion': 'equal_weight_probability', 'components': [comp_a, comp_b], 'weights': [0.5, 0.5]},
        extra, started, 502, [],
    )
    return res, fold_scores


def run_zlogit_blend(name: str, logits_a: dict[int, dict[int, np.ndarray]],
                     logits_b: dict[int, dict[int, np.ndarray]],
                     comp_a: str, comp_b: str,
                     y_dict: dict[int, np.ndarray]) -> tuple[dict, dict[int, dict[int, np.ndarray]]]:
    started = time.time()
    fold_scores: dict[int, dict[int, np.ndarray]] = {0: {}, 1: {}, 2: {}}
    extra = []
    for fold in CONFIG['folds']:
        f_idx = fold['fold']
        fit_a = np.concatenate([logits_a[f_idx][r] for r in fold['fit']])
        fit_b = np.concatenate([logits_b[f_idx][r] for r in fold['fit']])
        mu_a = float(np.mean(fit_a))
        sd_a = float(max(np.std(fit_a), 1e-6))
        mu_b = float(np.mean(fit_b))
        sd_b = float(max(np.std(fit_b), 1e-6))

        cal_a = np.concatenate([logits_a[f_idx][r] for r in fold['calibration']])
        cal_b = np.concatenate([logits_b[f_idx][r] for r in fold['calibration']])
        val_a = np.concatenate([logits_a[f_idx][r] for r in fold['validation']])
        val_b = np.concatenate([logits_b[f_idx][r] for r in fold['validation']])

        for r in fold['fit'] + fold['calibration'] + fold['validation']:
            za = (logits_a[f_idx][r] - mu_a) / sd_a
            zb = (logits_b[f_idx][r] - mu_b) / sd_b
            fold_scores[f_idx][r] = (0.5 * za + 0.5 * zb).astype(np.float64)

        extra.append({
            'seed': CONFIG['seed'] + f_idx,
            'components': [comp_a, comp_b],
            'weights': [0.5, 0.5],
            'fit_standardization': {
                comp_a: {'mu': mu_a, 'sigma': sd_a},
                comp_b: {'mu': mu_b, 'sigma': sd_b},
            },
            'diagnostic_logit_stats': {
                comp_a: {
                    'cal_mean': float(np.mean(cal_a)), 'cal_std': float(np.std(cal_a)),
                    'val_mean': float(np.mean(val_a)), 'val_std': float(np.std(val_a)),
                },
                comp_b: {
                    'cal_mean': float(np.mean(cal_b)), 'cal_std': float(np.std(cal_b)),
                    'val_mean': float(np.mean(val_b)), 'val_std': float(np.std(val_b)),
                },
            },
        })

    save_bank(f'{name}_scores.npz', fold_scores)
    res = finalize_from_scores(
        name, fold_scores, y_dict,
        {
            'fusion': 'fit_night_standardized_logit_equal_weight',
            'components': [comp_a, comp_b],
            'weights': [0.5, 0.5],
            'prob_to_logit_eps': LOGIT_EPS,
        },
        extra, started, 502, [],
    )
    return res, fold_scores


def main() -> None:
    t0 = time.time()
    print(f'Protocol SHA-256: {PROTOCOL_SHA256}', flush=True)
    print(f'Script SHA-256:   {SCRIPT_SHA256}', flush=True)
    y_dict = {r: load_y(r) for r in range(10)}
    x_dict = {r: load_multiscale(r) for r in range(10)}

    # 1. Exact V1 controls
    _, hgb_probs = run_hgb_control(x_dict, y_dict)
    _, cat_probs = run_catboost_control(x_dict, y_dict)
    _, champ_probs = run_prob_blend(
        'control_ensemble_hgb_catboost', hgb_probs, cat_probs,
        'control_hgb_multiscale_smooth5', 'control_catboost_depth6', y_dict,
    )

    # Convert tree probabilities to logits for fit-night standardized logit blends
    hgb_logits = {f: {r: prob_to_logit(arr) for r, arr in rmap.items()} for f, rmap in hgb_probs.items()}
    cat_logits = {f: {r: prob_to_logit(arr) for r, arr in rmap.items()} for f, rmap in cat_probs.items()}
    champ_logits = {f: {r: prob_to_logit(arr) for r, arr in rmap.items()} for f, rmap in champ_probs.items()}

    # 2. Pure tree-family standardized logit blend control
    run_zlogit_blend(
        'zlogit_hgb_catboost', hgb_logits, cat_logits,
        'control_hgb_multiscale_smooth5', 'control_catboost_depth6', y_dict,
    )

    # 3. Moderate-schedule class-weighted neural models (12 epochs, dropout 0.25)
    _, bitcn_probs, bitcn_logits = run_neural_model('bitcn_w64_e12_pw', 'bitcn', x_dict, y_dict, epochs=12, dropout=0.25)
    _, bigru_probs, bigru_logits = run_neural_model('bigru_h48_e12_pw', 'bigru', x_dict, y_dict, epochs=12, dropout=0.25)

    # 4. Matched probability blends vs fit-night-standardized logit blends
    run_prob_blend(
        'prob_blend_champ_bitcn', champ_probs, bitcn_probs,
        'control_ensemble_hgb_catboost', 'bitcn_w64_e12_pw', y_dict,
    )
    run_zlogit_blend(
        'zlogit_blend_champ_bitcn', champ_logits, bitcn_logits,
        'control_ensemble_hgb_catboost', 'bitcn_w64_e12_pw', y_dict,
    )
    run_prob_blend(
        'prob_blend_champ_bigru', champ_probs, bigru_probs,
        'control_ensemble_hgb_catboost', 'bigru_h48_e12_pw', y_dict,
    )
    run_zlogit_blend(
        'zlogit_blend_champ_bigru', champ_logits, bigru_logits,
        'control_ensemble_hgb_catboost', 'bigru_h48_e12_pw', y_dict,
    )

    print(f'All 10 candidates completed in {time.time() - t0:.1f}s.', flush=True)


if __name__ == '__main__':
    main()
