"""Approach 47: one 6 x 768 vector per second from the released Hypnos model. Usage: hypnos_features.py DATA_DIR OUT_DIR
Labels are never read. The library's demo notebook downloads the Dreem Open Dataset: never run it in this project."""
import sys
import time
from pathlib import Path
import numpy as np
import torch
from scipy.signal import resample_poly
from hypnos.data.preprocessing import causal_preprocess_signal
from hypnos.embedding import load_model, tokenize
from hypnos.embedding.infer import temporal_context

COL = {'eeg_c3': 0, 'eeg_c4': 1, 'eog_e1': 8, 'eog_e2': 9, 'emg_chin': 10, 'ecg': 11}  # raw100 columns, already 0.3-45 Hz
data, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
model, toks, meta = load_model('joncarter/hypnos', device='cuda')
spec = {m.name: m for m in meta.modalities}; order = [m.name for m in meta.modalities]
for r in range(15):
    f = out / f'hyp_{r}.npy'
    if f.exists():
        continue
    t0 = time.time(); raw = np.load(data / f'raw100_{r}.npy'); sec = len(raw) // 100; sig = {}
    for n, c in COL.items():
        assert spec[n].sample_rate == 128
        sig[n] = np.asarray(causal_preprocess_signal(resample_poly(raw[:, c].astype(np.float32), 32, 25), fs=128, modality=spec[n].preprocess_modality, notch_freq=50.0, tau_seconds=60.0)[0], np.float32)
        assert len(sig[n]) == sec * 128 and np.isfinite(sig[n]).all()
    tok, mask, ids = tokenize(toks, meta, sig, device='cuda', chunk_seconds=900); assert tok.shape[1] == sec
    tok = torch.cat([tok, tok[:, -1:]], 1)  # output t has seen seconds before t only, so second t is described by output t + 1
    z = temporal_context(model, tok, mask, ids, chunk_tokens=8192, device='cuda', autocast_dtype=torch.bfloat16)[1:]
    z = z[:, [order.index(n) for n in COL]].flatten(1).numpy(); assert z.shape == (sec, 4608) and np.isfinite(z).all()
    np.save(out / f'tmp_{r}.npy', z.astype(np.float16)); (out / f'tmp_{r}.npy').rename(f)
    print(r, z.shape, 'std', round(float(z.std()), 3), round(time.time() - t0, 1), 's', flush=True)
