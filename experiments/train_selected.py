"""Fit selected contextual model with an exclusively held-out calibration night."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='2'
from pathlib import Path
import sys,json,hashlib,time,platform
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import joblib
import numpy as np
import pandas as pd
import sklearn,scipy
from threadpoolctl import threadpool_limits
from beacon.evaluation import ROOT,DATA,load_y,calibrate,metrics
from supervised import enriched,hgb,FEATURE_DESCRIPTION


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    started=time.time()
    out=ROOT/'artifacts'/'selected';out.mkdir(parents=True,exist_ok=True)
    fit_records=list(range(9));calibration_records=[9];test_records=list(range(10,15))
    seed=42;max_fit_seconds=60000
    X=np.concatenate([enriched(r,True) for r in fit_records])
    Y=np.concatenate([load_y(r) for r in fit_records])
    rng=np.random.default_rng(seed)
    idx=rng.choice(len(Y),size=min(max_fit_seconds,len(Y)),replace=False)
    model=hgb(seed)
    with threadpool_limits(limits=2):
        model.fit(X[idx],Y[idx])
        calibration_score=model.predict_proba(enriched(9,True))[:,1]
    calibration_y=load_y(9)
    threshold=calibrate(calibration_y,calibration_score)
    calibration_prediction=(calibration_score>=threshold).astype(np.int8)
    print(f'Fit nights {fit_records}; calibration only {calibration_records}; threshold {threshold}',flush=True)
    predictions=[]
    for record in test_records:
        x=enriched(record,True)
        assert x.shape[1]==366 and np.isfinite(x).all()
        with threadpool_limits(limits=2):
            score=model.predict_proba(x)[:,1]
        assert np.isfinite(score).all()
        pred=(score>=threshold).astype(np.int8)
        predictions.append(pd.DataFrame({'identifier':record*100000+np.arange(len(pred)),'target':pred}))
        print(f'Predicted test night {record}: {len(pred)} seconds',flush=True)
    pred=pd.concat(predictions,ignore_index=True)
    sample=pd.read_csv(DATA/'sample.csv')
    assert sample.identifier.is_unique and pred.identifier.is_unique
    assert set(pred.identifier)==set(sample.identifier)
    submission=sample[['identifier']].merge(pred,on='identifier',how='left',sort=False,validate='one_to_one')
    assert len(submission)==145260 and submission.identifier.equals(sample.identifier)
    assert list(submission.columns)==['identifier','target']
    assert not submission.isna().any().any() and set(submission.target.unique())<={0,1}
    submission.to_csv(out/'submission_selected.csv',index=False)
    pd.DataFrame({'record':9,'second':np.arange(len(calibration_y)),'target':calibration_y,
                  'score':calibration_score,'prediction':calibration_prediction}).to_csv(out/'calibration_predictions.csv',index=False)
    bundle={'model':model,'threshold':threshold,'feature_spec':FEATURE_DESCRIPTION,'context_enabled':True,
            'feature_count':366,'fit_records':fit_records,'calibration_records':calibration_records,
            'seed':seed,'fit_sample_seconds':len(idx),'fit_sample_indices_sha256':hashlib.sha256(idx.tobytes()).hexdigest()}
    joblib.dump(bundle,out/'model.joblib',compress=3)
    np.save(out/'fit_sample_indices.npy',idx)
    manifest={
        'name':'hgb_enriched_stage_context','status':'ready_not_uploaded',
        'fit_records':fit_records,'calibration_records':calibration_records,'test_records':test_records,
        'refit_after_calibration':False,
        'protocol_note':'Fit on a uniform 60,000-second sample from nights 0–8. Night 9 is exclusively held out for cutoff calibration; model is NOT refitted afterwards. Calibration score is not independent validation.',
        'seed':seed,'fit_sample_seconds':len(idx),'available_fit_seconds':len(Y),
        'fit_sample_indices_sha256':bundle['fit_sample_indices_sha256'],
        'threshold':threshold,'threshold_candidates':'201 empirical calibration-score quantiles; maximize calibration F1',
        'feature_spec':FEATURE_DESCRIPTION,'context_enabled':True,'feature_count':366,
        'estimator_parameters':model.get_params(),'threads':2,
        'calibration_metrics':metrics(calibration_y,calibration_prediction,calibration_score),
        'submission_rows':len(submission),'predicted_arousal_seconds':int(submission.target.sum()),
        'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,
                    'scipy':scipy.__version__,'scikit_learn':sklearn.__version__,'joblib':joblib.__version__},
        'sha256':{'model.joblib':sha256(out/'model.joblib'),'submission_selected.csv':sha256(out/'submission_selected.csv'),
                  'fit_sample_indices.npy':sha256(out/'fit_sample_indices.npy'),
                  'experiments/train_selected.py':sha256(Path(__file__)),
                  'experiments/supervised.py':sha256(ROOT/'experiments/supervised.py'),
                  'src/beacon/evaluation.py':sha256(ROOT/'src/beacon/evaluation.py')},
        'elapsed_seconds':round(time.time()-started,2),
    }
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2),flush=True)

if __name__=='__main__':main()
