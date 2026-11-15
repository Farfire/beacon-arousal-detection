"""Preregistered equal-weight CatBoost/HGB ensemble with one final smoothing."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='2'
from pathlib import Path
import sys,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from scipy.ndimage import uniform_filter1d
from catboost import CatBoostClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from beacon.evaluation import ROOT,run_experiment
from normalized_catboost import BASE,CONFIGS
from multiscale import MODEL,feature_fn
class EqualWeightEnsemble:
    def __init__(self,seed):
        self.cat=CatBoostClassifier(**BASE,**CONFIGS['depth6'],random_seed=seed)
        self.hgb=HistGradientBoostingClassifier(**MODEL,random_state=seed)
    def fit(self,x,y):self.cat.fit(x,y);self.hgb.fit(x,y);return self
    def predict_proba(self,x):
        score=.5*self.cat.predict_proba(x)[:,1]+.5*self.hgb.predict_proba(x)[:,1]
        score=uniform_filter1d(score,5,mode='nearest')
        return np.column_stack((1-score,score))
def main():
    params=dict(feature_version='multiscale_v1_combined',feature_count=502,
        catboost={**BASE,**CONFIGS['depth6']},hgb=MODEL,weights=[.5,.5],smoothing_seconds=5,
        order='Fit both on identical fixed 60000 seconds; equal-weight unsmoothed probabilities; apply one 5-second mean; calibrate only fixed inner night.',
        selection='Single parent-requested preregistered weight combination, no outer-validation weight search.',
        normalization='Offline independently label-free full-night median/IQR plus future 5/15/30/60 second contexts.',
        experiment_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    run_experiment('normalized_catboost_hgb_equalweight',feature_fn('combined'),EqualWeightEnsemble,params,ROOT/'reports/normalized_catboost')
if __name__=='__main__':main()
