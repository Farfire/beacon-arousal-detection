"""V2 controlled training-budget ablation: 60k reference versus all fit seconds."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='2'
from pathlib import Path
import sys,json,hashlib,platform,time,warnings,copy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import sklearn,scipy
from threadpoolctl import threadpool_limits
import beacon.evaluation as ev
from multiscale import feature_fn,SmoothedClassifier,MODEL,builder
OUT=ev.ROOT/'reports/full_fit';OUT.mkdir(parents=True,exist_ok=True)
V2=json.loads((ev.ROOT/'configs/cv_fullfit_v2.json').read_text())

def references():
    for name in ['all_negative','all_positive','random_prevalence']:
        frames=[];folds=[]
        for fold in V2['folds']:
            p=np.concatenate([ev.load_y(r) for r in fold['fit']]).mean();rng=np.random.default_rng(V2['seed']+fold['fold']);fs=[]
            for r in fold['validation']:
                y=ev.load_y(r)
                pred=np.zeros(len(y),dtype=np.int8) if name=='all_negative' else np.ones(len(y),dtype=np.int8) if name=='all_positive' else (rng.random(len(y))<p).astype(np.int8)
                f=pd.DataFrame({'record':r,'second':np.arange(len(y)),'fold':fold['fold'],'target':y,'prediction':pred});frames.append(f);fs.append(f)
            f=pd.concat(fs);folds.append({**fold,'fit_prevalence':float(p),**ev.metrics(f.target.to_numpy(),f.prediction.to_numpy())})
        f=pd.concat(frames).sort_values(['record','second']);f.to_csv(OUT/f'v2_{name}_predictions.csv',index=False)
        d={'name':'v2_'+name,'status':'complete','params':{'protocol_version':'cv_fullfit_v2','budget':'untrained_reference','seed':42},'protocol':V2,'folds':folds,'pooled':ev.metrics(f.target.to_numpy(),f.prediction.to_numpy()),'per_night':{str(r):ev.metrics(g.target.to_numpy(),g.prediction.to_numpy()) for r,g in f.groupby('record')}}
        (OUT/f'v2_{name}.json').write_text(json.dumps(d,indent=2)+'\n')
        print(name,d['pooled'],flush=True)

def run(budget):
    cap=V2['budgets'][budget]['max_fit_seconds']
    config={**V2,'max_fit_seconds':cap,'active_budget':budget}
    # Process-local evaluator configuration only. Shared evaluator/config untouched.
    ev.CONFIG=config
    params={'protocol_version':'cv_fullfit_v2','budget':budget,'feature_fn':'multiscale.feature_fn(combined), unchanged502','model':MODEL,'estimator_all_params':builder(42).get_params(),'smoothing_seconds':5,'max_fit_seconds':cap,'normalization':'offline label-free full-night median/IQR, future5/15/30/60s context; unchanged','cutoff':'201 unique quantiles on full calibration only; >=','threads':2,'versions':{'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__,'scipy':scipy.__version__},'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'protocol_sha256':hashlib.sha256((ev.ROOT/'configs/cv_fullfit_v2.json').read_bytes()).hexdigest()}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        d=ev.run_experiment('v2_'+budget,feature_fn('combined'),SmoothedClassifier,params,OUT)
    d['warnings']=[str(w.message) for w in caught]
    for f in d['folds']:f['available_fit_seconds']=sum(len(ev.load_y(r)) for r in f['fit'])
    (OUT/f'v2_{budget}.json').write_text(json.dumps(d,indent=2)+'\n')
    return d

def final_fit():
    import joblib
    start=time.time();out=ev.ROOT/'artifacts/full_fit_v2';out.mkdir(parents=True,exist_ok=True)
    extract=feature_fn('combined');seed=42
    X=np.concatenate([extract(r) for r in range(9)]);Y=np.concatenate([ev.load_y(r) for r in range(9)])
    # Match all-row randomized fitting convention from V2 folds.
    idx=np.random.default_rng(seed).choice(len(Y),size=len(Y),replace=False)
    model=SmoothedClassifier(seed)
    with threadpool_limits(limits=2):
        model.fit(X[idx],Y[idx]);cal_score=model.predict_proba(extract(9))[:,1]
    threshold=ev.calibrate(ev.load_y(9),cal_score)
    modelpath=out/'model.joblib';joblib.dump({'model':model,'threshold':threshold},modelpath,compress=3)
    predictions=[]
    for r in range(10,15):
        with threadpool_limits(limits=2):score=model.predict_proba(extract(r))[:,1]
        assert np.isfinite(score).all()
        predictions.append(pd.DataFrame({'identifier':r*100000+np.arange(len(score)),'target':(score>=threshold).astype(np.int8)}))
    sample=pd.read_csv(ev.DATA/'sample.csv');pred=pd.concat(predictions,ignore_index=True)
    assert pred.identifier.is_unique and set(pred.identifier)==set(sample.identifier)
    sub=sample[['identifier']].merge(pred,on='identifier',how='left',validate='one_to_one',sort=False)
    assert len(sub)==145260 and sub.identifier.equals(sample.identifier) and not sub.isna().any().any() and set(sub.target.unique())<={0,1}
    path=out/'submission.csv';sub.to_csv(path,index=False)
    manifest={'protocol_version':'cv_fullfit_v2','budget':'all_fit_seconds','fit_records':list(range(9)),'calibration_records':[9],'refit_after_calibration':False,'fit_rows':len(Y),'seed':seed,'feature_count':X.shape[1],'threshold':threshold,'calibration_metrics':ev.metrics(ev.load_y(9),(cal_score>=threshold).astype(np.int8),cal_score),'fit_indices_sha256':hashlib.sha256(idx.tobytes()).hexdigest(),'submission_rows':len(sub),'predicted_positive_seconds':int(sub.target.sum()),'submission_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'model_sha256':hashlib.sha256(modelpath.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'protocol_sha256':hashlib.sha256((ev.ROOT/'configs/cv_fullfit_v2.json').read_bytes()).hexdigest(),'artifact_dir':str(out),'runtime_seconds':round(time.time()-start,2),'notes':'Offline full-night normalization/future context. New V2 data budget, not ordinary V1 score. No Kaggle upload.'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(OUT/'final_fit_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('FINAL',json.dumps(manifest),flush=True)

def main():
    references();control=run('control60k');full=run('all_fit_seconds')
    if full['pooled']['f1']>control['pooled']['f1']:final_fit()
if __name__=='__main__':main()
