"""Bounded spectral-context and Haar-wavelet ablation experiments.

Run: OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=src .venv/bin/python experiments/wavelet_context.py
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from sklearn.ensemble import HistGradientBoostingClassifier
from beacon.evaluation import ROOT, DATA, CONFIG, run_experiment

OUT=ROOT/'reports/wavelet_context'
CACHE=OUT/'cache'
CACHE.mkdir(parents=True,exist_ok=True)
HYP=pd.read_csv(DATA/'hypnograms.csv')


def past_change(x, seconds=30):
    """Current, exclusively preceding mean, difference. No cross-night mixing."""
    padded=np.concatenate([np.repeat(x[:1],seconds,axis=0),x],axis=0)
    cs=np.concatenate([np.zeros((1,x.shape[1]),dtype=np.float64),np.cumsum(padded,axis=0,dtype=np.float64)])
    past=((cs[seconds:-1]-cs[:-seconds-1])/seconds).astype(np.float32)
    return np.concatenate([x,past,x-past],axis=1).astype(np.float32)


def haar_energy(windows):
    """Five orthonormal Haar detail energies and final approximation energy."""
    current=np.pad(windows,((0,0),(0,6)),mode='symmetric').astype(np.float32)
    energies=[]
    for level in range(5):
        even,odd=current[:,::2],current[:,1::2]
        detail=(even-odd)/np.sqrt(2.)
        current=(even+odd)/np.sqrt(2.)
        energies.append(np.log1p(np.mean(detail**2,axis=1)))
    energies.append(np.log1p(np.mean(current**2,axis=1)))
    return np.column_stack(energies).astype(np.float32)


def prepare(record):
    dest=CACHE/f'components_v1_{record}.npz'
    if dest.exists():
        z=np.load(dest)
        return z['spectrum'],z['wavelet'],z['stage']
    signal=np.load(DATA/f'signal_{record}.npy',mmap_mode='r')
    n=signal.shape[1]//250
    spectra=[]
    wavelets=[]
    for ch in range(12):
        windows=np.asarray(signal[ch,:n*250]).reshape(n,250)
        centered=windows-windows.mean(axis=1,keepdims=True)
        if ch<8:
            # Per-second demeaned 1–40 Hz log power; no fitted transform.
            power=np.abs(np.fft.rfft(centered,axis=1)[:,1:41])**2
            spectra.append(np.log1p(power).astype(np.float32))
        wavelets.append(haar_energy(centered))
    # Fixed anatomical grouping; no data-fitted dimensionality reduction.
    wav=np.concatenate([np.mean(wavelets[:8],axis=0),np.mean(wavelets[8:10],axis=0),wavelets[10],wavelets[11]],axis=1)
    spectrum=past_change(np.mean(spectra,axis=0))
    wavelet=past_change(wav)
    hyp=HYP.loc[HYP.record==record].sort_values('start_s')
    seconds=np.arange(n)
    idx=np.searchsorted(hyp.start_s.to_numpy(),seconds,side='right')-1
    stages=hyp.stage.to_numpy()[np.clip(idx,0,len(hyp)-1)]
    stage=np.column_stack([stages==v for v in [-1,0,1,2,3,4]]).astype(np.float32)
    assert len(stage)==n and np.isfinite(spectrum).all() and np.isfinite(wavelet).all()
    np.savez_compressed(dest,spectrum=spectrum,wavelet=wavelet,stage=stage)
    print('Prepared wavelet/spectrum',record,spectrum.shape,wavelet.shape,flush=True)
    return spectrum,wavelet,stage


def feature_fn(kind):
    def extract(record):
        spectrum,wavelet,stage=prepare(record)
        pieces={'spectral':[spectrum,stage],'wavelet':[wavelet,stage],'combined':[spectrum,wavelet,stage]}[kind]
        return np.concatenate(pieces,axis=1)
    return extract


MODEL=dict(loss='log_loss',learning_rate=.08,max_iter=120,max_leaf_nodes=15,max_depth=None,
           min_samples_leaf=30,l2_regularization=2.,max_bins=127,early_stopping=False,
           class_weight='balanced')

def builder(seed):
    return HistGradientBoostingClassifier(**MODEL,random_state=seed)


class SmoothedClassifier:
    """Average predicted probability over five seconds within a recording."""
    def __init__(self, seed):
        self.model = builder(seed)
    def fit(self, x, y):
        self.model.fit(x, y)
        return self
    def predict_proba(self, x):
        probability = uniform_filter1d(self.model.predict_proba(x)[:, 1], size=5, mode='nearest')
        return np.column_stack([1-probability, probability])


def main():
    OUT.mkdir(exist_ok=True)
    import sys
    kinds=sys.argv[1:] or ['spectral','wavelet','combined','combined_smooth5']
    for kind in kinds:
        params={
          'feature_version':'v1', 'kind':kind, 'sample_rate_hz':250,
          'spectrum':'demean each second; log1p(abs(rfft)^2), bins 1–40Hz; average eight EEG channels',
          'wavelet':'orthonormal Haar, symmetric pad 250 to 256, five detail levels plus final approximation, log1p(mean squared coefficients), average within EEG8/EOG2 groups; retain EMG/ECG',
          'context_seconds':30,'context':'now; preceding-only mean padded with first second; now-minus-past',
          'sleep_stage':'one-hot [-1,0,1,2,3,4], expert provided 30s epochs',
          'model':MODEL, 'threads':2,
        }
        params['smoothing_seconds']=5 if kind=='combined_smooth5' else 1
        selected_builder=SmoothedClassifier if kind=='combined_smooth5' else builder
        run_experiment('hgb_'+kind+'_context',feature_fn('combined' if kind=='combined_smooth5' else kind),selected_builder,params,OUT)

if __name__=='__main__':main()
