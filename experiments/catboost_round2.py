"""CatBoost and offline multiscale signal context under fixed night CV."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='2'
from pathlib import Path
import sys,json,hashlib,platform,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import catboost
from catboost import CatBoostClassifier
from scipy.ndimage import uniform_filter1d
from beacon.evaluation import ROOT,run_experiment
from supervised import enriched,FEATURE_DESCRIPTION
OUT=ROOT/'reports'/'catboost'
CACHE=OUT/'cache';CACHE.mkdir(parents=True,exist_ok=True)

BASE_PARAMS=dict(loss_function='Logloss',auto_class_weights='Balanced',
    l2_leaf_reg=5.0,thread_count=2,verbose=False,allow_writing_files=False,
    use_best_model=False,border_count=64,random_strength=1.0,
    bootstrap_type='Bernoulli',subsample=.8,task_type='CPU')


def features(record,offline=False):
    base=enriched(record,True)
    if not offline:return base
    path=CACHE/f'offline_v1_{record}.npy'
    if path.exists():return np.load(path)
    now=base[:,:120].reshape(len(base),12,10)
    # 40 compact signals: 10 EEG-channel means, 10 EEG-channel deviations,
    # 10 averaged EOG measurements and all 10 chin-EMG measurements.
    summary=np.column_stack([now[:,:8].mean(axis=1),now[:,:8].std(axis=1),
                             now[:,8:10].mean(axis=1),now[:,10]])
    arrays=[base]
    for width in [11,31]:
        # Whole-night offline prediction permits +/-5 and +/-15 second context.
        smoothed=uniform_filter1d(summary,size=width,axis=0,mode='nearest')
        arrays.extend([smoothed,summary-smoothed])
    result=np.column_stack(arrays).astype(np.float32)
    assert result.shape==(len(base),526) and np.isfinite(result).all()
    np.save(path,result)
    return result


def builder(seed,iterations=400,depth=6,learning_rate=.08):
    return CatBoostClassifier(**BASE_PARAMS,iterations=iterations,depth=depth,
                              learning_rate=learning_rate,random_seed=seed)


SPECS=[
 ('catboost_context_d6',False,400,6,.08),
 ('catboost_offline_d6',True,500,6,.07),
 ('catboost_offline_d7',True,400,7,.08),
]


def main():
    selected=set(sys.argv[1:])
    for name,offline,iterations,depth,rate in SPECS:
        if selected and name not in selected:continue
        model_params=builder(42,iterations,depth,rate).get_params()
        params={'estimator':model_params,'base_features':FEATURE_DESCRIPTION,
                'causal_context_seconds':30,'feature_count':526 if offline else 366,
                'offline_context':{'enabled':offline,'window_width_seconds':[11,31] if offline else [],
                    'summary_measurements':40 if offline else 0,
                    'summary_spec':'EEG mean10/std10, EOG mean10, EMG10; centered means and deviations; nearest boundary',
                    'future_signals_allowed':'Full test recordings are available; labels never used in feature extraction'},
                'versions':{'catboost':catboost.__version__,'numpy':np.__version__,'python':platform.python_version()},
                'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'sources':['https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier',
                           'https://catboost.ai/docs/en/references/training-parameters/common']}
        print('START',name,flush=True)
        run_experiment(name,lambda r:features(r,offline),
            lambda seed:builder(seed,iterations,depth,rate),params,OUT)

if __name__=='__main__':main()
