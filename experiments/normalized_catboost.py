"""Bounded CatBoost comparison on offline per-night normalized/context features."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='2'
from pathlib import Path
import sys,json,hashlib,platform
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import catboost,numpy as np,scipy,sklearn
from catboost import CatBoostClassifier
from scipy.ndimage import uniform_filter1d
from beacon.evaluation import ROOT,run_experiment
from multiscale import feature_fn
OUT=ROOT/'reports/normalized_catboost'
CONFIGS={
 'depth6':dict(iterations=600,depth=6,learning_rate=.06),
 'depth8':dict(iterations=600,depth=8,learning_rate=.06),
}
BASE=dict(loss_function='Logloss',auto_class_weights='Balanced',l2_leaf_reg=3.,thread_count=2,verbose=False,allow_writing_files=False,task_type='CPU')
class SmoothedCatBoost:
    def __init__(self,seed,config):self.model=CatBoostClassifier(**BASE,**config,random_seed=seed)
    def fit(self,x,y):self.model.fit(x,y);return self
    def predict_proba(self,x):
        score=uniform_filter1d(self.model.predict_proba(x)[:,1],size=5,mode='nearest')
        return np.column_stack((1-score,score))
def main():
    for variant in sys.argv[1:] or CONFIGS:
        config=CONFIGS[variant]
        params=dict(feature_version='multiscale_v1_combined',feature_count=502,
         normalization='Per whole night independently, label-free median and IQR; minimum IQR .05; clip [-12,12]. Uses full unlabeled validation/test nights.',
         context_seconds=[5,15,30,60],context='Exclusive past and future means plus differences, repeat boundary values; offline future information allowed.',
         smoothing_seconds=5,model={**BASE,**config},early_stopping=False,
         versions=dict(python=platform.python_version(),catboost=catboost.__version__,numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),
         experiment_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         feature_source_sha256=hashlib.sha256((ROOT/'experiments/multiscale.py').read_bytes()).hexdigest(),
         sources=[dict(url='https://catboost.ai/docs/en/references/training-parameters/common',accessed='2026-11-15',motivation='Fixed CPU boosting with balanced class weights; fixed iterations, no early stopping.')])
        result=run_experiment('normalized_catboost_'+variant,feature_fn('combined'),lambda seed:SmoothedCatBoost(seed,config),params,OUT)
        print('COMPLETE',variant,json.dumps(result['pooled']),flush=True)
if __name__=='__main__':main()
