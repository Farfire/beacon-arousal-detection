"""Complementary cached Haar/spectral features added to frozen multiscale champion.

Offline: label-free full-night robust normalization and future context are used.
No feature or cutoff selection uses outer-validation labels within an individual run.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='2'
from pathlib import Path
import sys,json,hashlib,platform,warnings
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import scipy,sklearn
from beacon.evaluation import ROOT,run_experiment
from multiscale import feature_fn as multiscale_features,robust_night,exclusive_past,SmoothedClassifier,MODEL
from wavelet_context import prepare
OUT=ROOT/'reports/wavelet_multiscale'
CACHE=OUT/'cache'
CACHE.mkdir(parents=True,exist_ok=True)
VARIANTS=['haar_compact','haar_context','haar_spectral']

def contextual(x,windows,include_means):
    pieces=[x]
    for seconds in windows:
        past=exclusive_past(x,seconds)
        future=exclusive_past(x[::-1],seconds)[::-1]
        if include_means:pieces.extend([past,future])
        pieces.extend([x-past,x-future])
    return pieces

def spectral_summary(spectrum):
    # Cached first 40 columns are mean EEG log1p power at integer 1..40 Hz.
    # expm1 inverts that stored geometric log summary, not the channel-mean power.
    power=np.expm1(np.clip(spectrum[:,:40].astype(np.float64),0,60))
    probability=power/np.maximum(power.sum(axis=1,keepdims=True),1e-12)
    entropy=-(probability*np.log(np.maximum(probability,1e-12))).sum(axis=1)/np.log(40)
    bands=[power[:,a-1:b].sum(axis=1) for a,b in [(1,4),(5,8),(9,12),(13,16),(17,30),(31,40)]]
    logbands=np.log(np.maximum(np.column_stack(bands),1e-12))
    ratios=np.column_stack([logbands[:,j]-logbands[:,0] for j in range(1,6)])
    fastslow=np.log(np.maximum(power[:,15:40].sum(axis=1),1e-12))-np.log(np.maximum(power[:,:8].sum(axis=1),1e-12))
    return np.column_stack([entropy,ratios,fastslow]).astype(np.float32)

def feature_fn(variant):
    def extract(record):
        path=CACHE/f'wavelet_multiscale_v1_{record}_{variant}.npy'
        if path.exists():return np.load(path)
        base=multiscale_features('combined')(record)
        spectrum,wavelet,_=prepare(record)
        haar=robust_night(wavelet[:,:24])
        if variant=='haar_context':extra=contextual(haar,[5,30],True)
        else:extra=contextual(haar,[30],False)
        if variant=='haar_spectral':extra+=contextual(robust_night(spectral_summary(spectrum)),[5,30],True)
        result=np.column_stack([base,*extra]).astype(np.float32)
        assert result.shape[0]==base.shape[0] and np.isfinite(result).all()
        np.save(path,result)
        print('Prepared',variant,record,result.shape,flush=True)
        return result
    return extract

def main():
    for variant in sys.argv[1:] or VARIANTS:
        params={'feature_version':'wavelet_multiscale_v1','variant':variant,'base':'multiscale.feature_fn(combined), 502 features','haar':'cached wavelet_context.prepare: five orthonormal Haar details plus final approximation, symmetric pad 250 to256, log1p mean squared coefficients; EEG8/EOG2 means, EMG and ECG separate; first24 current components only','haar_normalization':'whole-night label-free median/IQR max(.05), clip[-12,12]','haar_context_seconds':[5,30] if variant=='haar_context' else [30],'haar_context_means':variant=='haar_context','spectral_extra': 'normalized Shannon entropy across cached geometric EEG power bins1..40, log ratios bands5..8/9..12/13..16/17..30/31..40 to1..4 and16..40 to1..8; current and5/30s bidirectional means/differences' if variant=='haar_spectral' else None,'latency':'offline; uses full-night label-free normalization, future signal context and centered5s probability averaging','smoothing_seconds':5,'model':MODEL,'threads':2,'versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__},'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'protocol_sha256':hashlib.sha256((ROOT/'configs/cv.json').read_bytes()).hexdigest(),'sources':['Existing experiments/wavelet_context.py Haar transform, no external model/data or dependencies']}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result=run_experiment('hgb_'+variant+'_smooth5',feature_fn(variant),SmoothedClassifier,params,OUT)
        result['warnings']=[str(w.message) for w in caught]
        (OUT/('hgb_'+variant+'_smooth5.json')).write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
