"""Preregistered two-night cutoff diagnostic; no validation-driven selection."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='2'
from pathlib import Path
import sys,json,time,hashlib,platform,warnings
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
import scipy,sklearn,catboost
from threadpoolctl import threadpool_limits
from beacon.evaluation import ROOT,load_base,load_y,metrics,calibrate
from supervised import rf,hgb,enriched
from multiscale import SmoothedClassifier,feature_fn
from normalized_catboost import SmoothedCatBoost,CONFIGS

OUT=ROOT/'reports/calibration_v4'
CONFIG=json.loads((ROOT/'configs/cv_calibration_v4.json').read_text())


def f1_curve(y,score,cutoffs):
    order=np.argsort(score); s=score[order]; positives=np.r_[0,np.cumsum(y[order])]
    below=np.searchsorted(s,cutoffs,side='left')
    tp=positives[-1]-positives[below]
    return np.divide(2*tp,len(y)-below+positives[-1],out=np.zeros(len(cutoffs)),where=(len(y)-below+positives[-1])!=0)


def cutoffs_for(y,s,calibration):
    grid=np.unique(np.quantile(np.concatenate([s[r] for r in calibration]),np.linspace(0,1,201)))
    curves=[f1_curve(y[r],s[r],grid) for r in calibration]
    pooled=f1_curve(np.concatenate([y[r] for r in calibration]),np.concatenate([s[r] for r in calibration]),grid)
    own={r:calibrate(y[r],s[r]) for r in calibration}
    thresholds={'single_common_grid':float(grid[np.argmax(curves[0])]),'pooled_two':float(grid[np.argmax(pooled)]),'worst_two':float(grid[np.argmax(np.min(curves,axis=0))])}
    assert thresholds['pooled_two']==calibrate(np.concatenate([y[r] for r in calibration]),np.concatenate([s[r] for r in calibration]))
    reliability={'grid':grid.tolist(),'pooled_f1_curve':pooled.tolist(),'night_f1_curves':{str(r):c.tolist() for r,c in zip(calibration,curves)},'individual_cutoffs':own,'cross_night_transfer':{str(r):{str(q):metrics(y[q],(s[q]>=own[r]).astype(np.int8)) for q in calibration} for r in calibration}}
    return thresholds,reliability


def self_check():
    y=np.array([0,1,1,0],dtype=np.int8);s=np.array([.1,.5,.5,.9]);grid=np.array([.1,.5,.9,1.])
    assert np.allclose(f1_curve(y,s,grid),[metrics(y,(s>=t).astype(np.int8))['f1'] for t in grid])
    assert np.array_equal(f1_curve(np.zeros(4),s,grid),np.zeros(4))
    thresholds,_=cutoffs_for({0:y,1:y},{0:s,1:s},[0,1])
    assert all(np.array_equal(s>=t,s>=thresholds['single_common_grid']) for t in thresholds.values())
    coverage=[]
    for f in CONFIG['folds']:
        a,b,c=map(set,(f['fit'],f['calibration'],f['validation']))
        assert not(a&b or a&c or b&c) and a|b|c==set(range(10)) and len(b)==2
        coverage.extend(c)
    assert sorted(coverage)==list(range(10))


def main():
    self_check();OUT.mkdir(parents=True,exist_ok=True);(OUT/'cache').mkdir(exist_ok=True)
    protocol_hash=hashlib.sha256(json.dumps(CONFIG,sort_keys=True).encode()).hexdigest()
    sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'experiments/multiscale.py',ROOT/'experiments/supervised.py',ROOT/'experiments/normalized_catboost.py',ROOT/'src/beacon/evaluation.py']}
    provenance=dict(protocol=CONFIG,protocol_sha256=protocol_hash,source_hashes=sources,versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,catboost=catboost.__version__),threads=2,normalization='Existing offline label-free whole-night median/IQR and future context for multiscale; original unnormalized references unchanged',selection='Preregistered; exploratory development only. No validation-selected settings.',sources_plan='reports/calibration_v4/PLAN.md')
    (OUT/'status.json').write_text(json.dumps(dict(status='running',**provenance),indent=2)+'\n')
    y={r:load_y(r) for r in range(10)}
    specs=[('rf72',load_base,rf),('contextual_hgb',lambda r:enriched(r,True),hgb),('multiscale_hgb',feature_fn('combined'),SmoothedClassifier),('catboost_depth6',feature_fn('combined'),lambda seed:SmoothedCatBoost(seed,CONFIGS['depth6'])),('equalweight_ensemble',None,None)]
    for name,features,builder in specs:
        started=time.time();frames={m:[] for m in ('single_common_grid','pooled_two','worst_two')};folds={m:[] for m in frames};warns=[];estimator_settings=[]
        x={r:features(r).astype(np.float32) for r in range(10)} if features else None
        if x is not None:
            for r in x:assert len(x[r])==len(y[r]) and np.isfinite(x[r]).all()
        for fold in CONFIG['folds']:
            tick=time.time();seed=CONFIG['seed']+fold['fold'];fit=fold['fit'];cal=fold['calibration'];val=fold['validation']
            if builder:
                X=np.concatenate([x[r] for r in fit]);Y=np.concatenate([y[r] for r in fit]);idx=np.random.default_rng(seed).choice(len(Y),min(len(Y),CONFIG['max_fit_seconds']),replace=False)
                model=builder(seed);base=getattr(model,'model',model);estimator_settings.append(dict(fold=fold['fold'],seed=seed,class_name=type(base).__name__,params=base.get_params(),fit_available_seconds=len(Y),fit_sample_seconds=len(idx),fit_positive_seconds=int(Y[idx].sum()),sample_index_sha256=hashlib.sha256(idx.tobytes()).hexdigest()))
                with warnings.catch_warnings(record=True) as caught,threadpool_limits(limits=2):
                    warnings.simplefilter('always');model.fit(X[idx],Y[idx]);s={r:model.predict_proba(x[r])[:,1] for r in cal+val}
                warns.extend(dict(fold=fold['fold'],category=str(w.category.__name__),message=str(w.message)) for w in caught)
                del X,Y,model
            else:
                s={}
                for r in cal+val:
                    with np.load(OUT/f'cache/multiscale_hgb_fold{fold["fold"]}_night{r}.npz') as a,np.load(OUT/f'cache/catboost_depth6_fold{fold["fold"]}_night{r}.npz') as b:
                        assert np.array_equal(a['target'],y[r]) and np.array_equal(b['target'],y[r]);s[r]=(a['score']+b['score'])/2
                estimator_settings.append(dict(fold=fold['fold'],seed=seed,components=['multiscale_hgb','catboost_depth6'],weights=[.5,.5],fit_sample_seconds=CONFIG['max_fit_seconds'],smoothing='Each component smoothed5 before equal average; linear equivalent to average then smooth5'))
            for r in s:
                assert len(s[r])==len(y[r]) and np.isfinite(s[r]).all()
                np.savez_compressed(OUT/f'cache/{name}_fold{fold["fold"]}_night{r}.npz',score=s[r],target=y[r])
            thresholds,reliability=cutoffs_for(y,s,cal)
            for method,t in thresholds.items():
                parts=[]
                for r in val:
                    part=pd.DataFrame(dict(record=r,second=np.arange(len(y[r])),fold=fold['fold'],target=y[r],score=s[r],prediction=(s[r]>=t).astype(np.int8),threshold=t));parts.append(part);frames[method].append(part)
                ff=pd.concat(parts);folds[method].append(dict(**fold,seed=seed,threshold=t,fit_sample_seconds=CONFIG['max_fit_seconds'],elapsed_seconds=time.time()-tick,calibration_metrics={str(r):metrics(y[r],(s[r]>=t).astype(np.int8),s[r]) for r in cal},calibration_reliability=reliability,**metrics(ff.target.to_numpy(),ff.prediction.to_numpy(),ff.score.to_numpy())))
            print(name,'fold',fold['fold'],'cutoffs',thresholds,'f1',{m:folds[m][-1]['f1'] for m in folds},flush=True)
        for method,parts in frames.items():
            frame=pd.concat(parts,ignore_index=True).sort_values(['record','second']);assert len(frame)==sum(map(len,y.values())) and not frame.duplicated(['record','second']).any()
            run_name=f'v4_{name}_{method}';frame.to_csv(OUT/f'{run_name}_predictions.csv',index=False)
            result=dict(name=run_name,status='complete',**provenance,params=dict(protocol_version='cv_calibration_v4',method=method,estimator_settings=estimator_settings,feature_count=x[0].shape[1] if x else 502),folds=folds[method],pooled=metrics(frame.target.to_numpy(),frame.prediction.to_numpy(),frame.score.to_numpy()),per_night={str(r):metrics(f.target.to_numpy(),f.prediction.to_numpy(),f.score.to_numpy()) for r,f in frame.groupby('record')},warnings=warns,elapsed_seconds=time.time()-started)
            (OUT/f'{run_name}.json').write_text(json.dumps(result,indent=2)+'\n');print('COMPLETE',run_name,result['pooled'],flush=True)
        del x
    (OUT/'status.json').write_text(json.dumps(dict(status='complete',**provenance),indent=2)+'\n')

if __name__=='__main__':
    if '--self-check' in sys.argv:self_check();print('Self-check passed')
    else:main()
