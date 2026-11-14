"""Three fixed multiscale offline-context experiments, whole-night validation."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='2'
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from scipy.ndimage import uniform_filter1d
from sklearn.ensemble import HistGradientBoostingClassifier
from beacon.evaluation import ROOT,run_experiment
from supervised import enriched

OUT=ROOT/'reports/multiscale'
CACHE=OUT/'cache'
CACHE.mkdir(parents=True,exist_ok=True)
WINDOWS=(5,15,30,60)
MODEL=dict(loss='log_loss',learning_rate=.065,max_iter=200,max_leaf_nodes=31,
           min_samples_leaf=35,l2_regularization=3.,max_bins=127,
           early_stopping=False,class_weight='balanced')


def robust_night(x):
    """Label-free whole-night median/IQR normalization, also at inference."""
    med=np.median(x,axis=0)
    lo,hi=np.quantile(x,[.25,.75],axis=0)
    scale=np.maximum(hi-lo,.05)
    return np.clip((x-med)/scale,-12,12).astype(np.float32)


def exclusive_past(x,seconds):
    pad=np.concatenate([np.repeat(x[:1],seconds,axis=0),x])
    cs=np.concatenate([np.zeros((1,x.shape[1])),np.cumsum(pad,axis=0,dtype=np.float64)])
    return ((cs[seconds:-1]-cs[:-seconds-1])/seconds).astype(np.float32)


def grouped(x):
    """16 grouped dimensions from channel-major 12x10 enriched measurements."""
    v=x.reshape(len(x),12,10)
    return np.column_stack([v[:,:8,:].mean(axis=1),
                            v[:,8:10,0].mean(axis=1),v[:,8:10,3].mean(axis=1),
                            v[:,10,:4]]).astype(np.float32)


def feature_fn(variant):
    def extract(record):
        cache=CACHE/f'multiscale_v1_{record}_{variant}.npy'
        if cache.exists():return np.load(cache)
        base=enriched(record,False)
        raw=base[:,:120]
        norm=robust_night(raw)
        group=grouped(norm)
        pieces=[norm,base[:,120:126]]
        if variant!='normalized':pieces.append(raw)
        for seconds in WINDOWS:
            past=exclusive_past(group,seconds)
            future=exclusive_past(group[::-1],seconds)[::-1]
            pieces.extend([past,future,group-past,group-future])
        result=np.column_stack(pieces).astype(np.float32)
        assert len(result)==len(base) and np.isfinite(result).all()
        np.save(cache,result)
        print('Prepared',variant,record,result.shape,flush=True)
        return result
    return extract


def builder(seed):return HistGradientBoostingClassifier(**MODEL,random_state=seed)


class SmoothedClassifier:
    def __init__(self,seed):self.model=builder(seed)
    def fit(self,x,y):
        self.model.fit(x,y)
        return self
    def predict_proba(self,x):
        score=uniform_filter1d(self.model.predict_proba(x)[:,1],5,mode='nearest')
        return np.column_stack([1-score,score])


class WakeGatedClassifier(SmoothedClassifier):
    """Set all expert wake-stage predictions to zero after smoothing."""
    def predict_proba(self,x):
        probability=super().predict_proba(x)[:,1]
        probability[x[:,121]>.5]=0.
        return np.column_stack([1-probability,probability])


def model_builder(variant):
    if variant=='combined_smooth5_wakegate':return WakeGatedClassifier
    if variant=='combined_smooth5':return SmoothedClassifier
    return builder


def main():
    variants=sys.argv[1:] or ['normalized','combined','combined_smooth5']
    for variant in variants:
        params={
            'feature_version':'multiscale_v1','variant':variant,
            'base_features':'12 channels x log1p std/RMS/peak-to-peak/line-length + six relative log10 bandpowers, original enriched_v1 from supervised.py',
            'bands_hz':[[.5,4],[4,8],[8,12],[12,16],[16,30],[30,45]],
            'normalization':'separately per whole night, no labels: (feature - median) / max(IQR,.05); clip [-12,12]',
            'normalization_scope':'Offline label-free per-night adaptation; deliberately uses unlabeled full validation/test recording, never any validation labels or cross-night fitted stats.',
            'raw_feature_inclusion':variant!='normalized',
            'context_groups':'mean EEG all10 measurements; mean EOG std+line-length; EMG all4 amplitude measurements =16 dimensions',
            'context_seconds':list(WINDOWS),'context':'exclusively previous/following mean, now-minus-previous/following; repeat first/last second at night bounds',
            'stage':'one-hot six provided expert sleep stages',
            'smoothing_seconds':5 if 'smooth5' in variant else 1,
            'wake_gate':variant=='combined_smooth5_wakegate',
            'model':MODEL,'threads':2,
        }
        run_experiment('hgb_multiscale_'+variant,feature_fn(variant),model_builder(variant),params,OUT)

if __name__=='__main__':main()
