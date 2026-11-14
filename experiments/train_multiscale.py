"""Train selected multiscale model: nights0–8 fit,9 calibration, no refit."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='2'
from pathlib import Path
import sys,json,time,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from beacon.evaluation import ROOT,DATA,load_y,calibrate,metrics
from multiscale import feature_fn,model_builder


def main():
    variant=sys.argv[1] if len(sys.argv)>1 else 'combined_smooth5_wakegate'
    out=ROOT/'artifacts/multiscale'/variant
    out.mkdir(parents=True,exist_ok=True)
    start=time.time(); extract=feature_fn(variant)
    fit=list(range(9));cal=9;seed=42
    lengths=[len(load_y(r)) for r in fit]
    bounds=np.cumsum([0]+lengths)
    selected=np.random.default_rng(seed).choice(sum(lengths),60000,replace=False)
    X=None;Y=np.empty(len(selected),dtype=np.int8)
    for r in fit:
        data=extract(r)
        if X is None:X=np.empty((len(selected),data.shape[1]),dtype=np.float32)
        positions=np.flatnonzero((selected>=bounds[r])&(selected<bounds[r+1]))
        seconds=selected[positions]-bounds[r]
        X[positions]=data[seconds];Y[positions]=load_y(r)[seconds]
    model=model_builder(variant)(seed)
    with threadpool_limits(limits=2):
        model.fit(X,Y)
        cal_score=model.predict_proba(extract(cal))[:,1]
    threshold=calibrate(load_y(cal),cal_score)
    print('Fitted',variant,'cutoff',threshold,flush=True)
    model_path=out/'model.joblib'
    joblib.dump({'model':model,'threshold':threshold,'variant':variant},model_path,compress=3)
    sample=pd.read_csv(DATA/'sample.csv')
    predictions=[]
    for r in range(10,15):
        with threadpool_limits(limits=2):score=model.predict_proba(extract(r))[:,1]
        predictions.append(pd.DataFrame({'identifier':r*100000+np.arange(len(score)),
                                         'target':(score>=threshold).astype(np.int8)}))
        print('Predicted',r,len(score),flush=True)
    pred=pd.concat(predictions,ignore_index=True)
    assert pred.identifier.is_unique and sample.identifier.is_unique
    assert set(pred.identifier)==set(sample.identifier)
    submission=sample[['identifier']].merge(pred,on='identifier',how='left',validate='one_to_one',sort=False)
    assert submission.identifier.equals(sample.identifier) and len(submission)==145260
    assert not submission.isna().any().any() and set(submission.target.unique())<={0,1}
    target=out/'submission.csv';submission.to_csv(target,index=False)
    manifest={'variant':variant,'fit_records':fit,'calibration_records':[cal],'fit_sample_seconds':60000,
              'seed':seed,'refit_after_calibration':False,'feature_count':X.shape[1],'threshold':threshold,
              'calibration_metrics':metrics(load_y(cal),(cal_score>=threshold).astype(np.int8),cal_score),
              'fit_indices_sha256':hashlib.sha256(selected.tobytes()).hexdigest(),
              'submission_rows':len(submission),'predicted_positive_seconds':int(submission.target.sum()),
              'submission_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
              'model_sha256':hashlib.sha256(model_path.read_bytes()).hexdigest(),
              'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'feature_model_source_sha256':hashlib.sha256((ROOT/'experiments/multiscale.py').read_bytes()).hexdigest(),
              'runtime_seconds':round(time.time()-start,2),
              'notes':'Full-night label-free median/IQR and future context used per record; calibration score is not outer-validation performance. No Kaggle upload.'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2),flush=True)

if __name__=='__main__':main()
