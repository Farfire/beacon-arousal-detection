"""Preregistered fixed-window PSD ablation; original whole-night V1 protocol."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='2'
from pathlib import Path
import sys,json,time,hashlib,platform,warnings,traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
import scipy,sklearn,catboost
from scipy.signal import welch,butter,sosfiltfilt,get_window
from threadpoolctl import threadpool_limits
from beacon.evaluation import ROOT,DATA,CONFIG,load_base,load_y,metrics,calibrate
from supervised import rf,hgb,enriched,BANDS
from multiscale import feature_fn,SmoothedClassifier,robust_night
from normalized_catboost import SmoothedCatBoost,CONFIGS

OUT=ROOT/'reports/spectral_windows'
CACHE=OUT/'cache'
VARIANTS=('welch4','welch8','bandpass_welch4')
SPECS=('rf72_control','contextual_hgb_control','hgb_control','catboost_control','ensemble_control')+VARIANTS+tuple(v+'_blend' for v in VARIANTS)


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def f1_curve(y,s,grid):
    order=np.argsort(s);score=s[order];tp_prefix=np.r_[0,np.cumsum(y[order])]
    below=np.searchsorted(score,grid,side='left');tp=tp_prefix[-1]-tp_prefix[below]
    den=len(y)-below+tp_prefix[-1]
    return np.divide(2*tp,den,out=np.zeros(len(grid)),where=den!=0)


def calibration_details(y,s):
    grid=np.unique(np.quantile(s,np.linspace(0,1,201)));curve=f1_curve(y,s,grid)
    t=float(grid[np.argmax(curve)])
    blocks=[]
    for idx in np.array_split(np.arange(len(y)),3):
        g=np.unique(np.quantile(s[idx],np.linspace(0,1,201)))
        blocks.append(dict(start_second=int(idx[0]),stop_second=int(idx[-1]+1),own_cutoff=float(g[np.argmax(f1_curve(y[idx],s[idx],g))]),at_selected_cutoff=metrics(y[idx],(s[idx]>=t).astype(np.int8))))
    return t,dict(grid=grid.tolist(),f1_curve=curve.tolist(),thirds=blocks,selected_metrics=metrics(y,(s>=t).astype(np.int8),s),note='Contiguous thirds are descriptive reliability diagnostics only; no settings or cutoff selected on them.')


def bandpowers(channel,window_seconds,filtered=False,batch=512):
    assert len(channel)%250==0
    n=len(channel)//250; length=window_seconds*250;pad=(length-250)//2
    if filtered:
        channel=sosfiltfilt(butter(4,[.5,45],btype='bandpass',fs=250,output='sos'),channel,padtype='odd')
    padded=np.pad(channel,(pad,pad),mode='edge')
    windows=np.lib.stride_tricks.sliding_window_view(padded,length)[::250]
    assert windows.shape==(n,length)
    out=np.empty((n,6),dtype=np.float32)
    for start in range(0,n,batch):
        f,p=welch(windows[start:start+batch],fs=250,window=get_window('hann',1000,fftbins=True),nperseg=1000,noverlap=500,nfft=1000,detrend='constant',return_onesided=True,scaling='density',axis=-1,average='mean')
        total=p[:,(f>=.5)&(f<45)].sum(axis=1)+1e-12
        out[start:start+batch]=np.column_stack([np.log10(p[:,(f>=lo)&(f<hi)].sum(axis=1)/total+1e-6) for lo,hi in BANDS])
    assert np.isfinite(out).all()
    return out


def features(record,variant):
    path=CACHE/f'{variant}_features_night{record}.npy'
    if path.exists():return np.load(path)
    started=time.time();sig=np.load(DATA/f'signal_{record}.npy',mmap_mode='r')
    raw=np.column_stack([bandpowers(sig[ch],8 if variant=='welch8' else 4,variant=='bandpass_welch4') for ch in range(12)])
    base=feature_fn('combined')(record)
    x=np.column_stack([base,raw,robust_night(raw)]).astype(np.float32)
    assert x.shape==(sig.shape[1]//250,646) and np.isfinite(x).all()
    np.save(path,x);print('FEATURES',variant,record,x.shape,'seconds',round(time.time()-started,2),flush=True)
    return x


def self_check():
    t=np.arange(250*12)/250
    for w in (4,8):
        for hz,band in [(2,0),(6,1),(10,2),(14,3),(20,4),(35,5)]:
            v=bandpowers(np.sin(2*np.pi*hz*t),w)
            assert np.all(np.argmax(v[4:-4],axis=1)==band),(w,hz,v)
        z=bandpowers(np.zeros_like(t),w);assert z.shape==(12,6) and np.isfinite(z).all()
        pad=(w*250-250)//2
        windows=np.lib.stride_tricks.sliding_window_view(np.pad(np.arange(3000),(pad,pad),mode='edge'),w*250)[::250]
        assert windows.shape==(12,w*250) and windows[4,0]==4*250-pad
        assert windows[4,-1]==4*250-pad+w*250-1 and windows[0,0]==0 and windows[-1,-1]==2999
    v=bandpowers(np.sin(2*np.pi*10*t),4,True);assert np.all(np.argmax(v[4:-4],axis=1)==2)
    yy=np.array([0,1,1,0],dtype=np.int8);s=np.array([.1,.5,.5,.9]);g=np.array([.1,.5,.9,1.])
    assert np.allclose(f1_curve(yy,s,g),[metrics(yy,(s>=q).astype(np.int8))['f1'] for q in g])
    assert calibration_details(yy,s)[0]==calibrate(yy,s)
    coverage=[]
    for fold in CONFIG['folds']:
        a,b,c=map(set,(fold['fit'],fold['calibration'],fold['validation']))
        assert not(a&b or a&c or b&c) and a|b|c==set(range(10));coverage.extend(c)
    assert sorted(coverage)==list(range(10))


def main():
    self_check();OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(exist_ok=True)
    sources={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),ROOT/'experiments/supervised.py',ROOT/'experiments/multiscale.py',ROOT/'experiments/normalized_catboost.py',ROOT/'src/beacon/evaluation.py']}
    provenance=dict(protocol=CONFIG,protocol_sha256=hashlib.sha256(json.dumps(CONFIG,sort_keys=True).encode()).hexdigest(),protocol_file_sha256=digest(ROOT/'configs/cv.json'),source_hashes=sources,versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,catboost=catboost.__version__),threads=2,sources_plan='reports/spectral_windows/PLAN.md',normalization='Original offline label-free whole-night median/IQR; same transform for appended72 relative bandpowers, minIQR.05 clip[-12,12]. Complete-record future information retained.',selection='Preregistered fixed variants; reused validation nights are exploratory development data.')
    (OUT/'status.json').write_text(json.dumps(dict(status='running',**provenance),indent=2)+'\n')
    y={r:load_y(r) for r in range(10)}
    for name in SPECS:
        result_path=OUT/f'{name}.json'
        if result_path.exists():
            old=json.loads(result_path.read_text());assert old['status']=='complete' and old['source_hashes']==sources
            print('RESUME complete',name,flush=True);continue
        started=time.time();frames=[];folds=[];warns=[];settings=[]
        if name=='rf72_control':feature=load_base;builder=rf
        elif name=='contextual_hgb_control':feature=lambda r:enriched(r,True);builder=hgb
        elif name=='hgb_control':feature=feature_fn('combined');builder=SmoothedClassifier
        elif name=='catboost_control':feature=feature_fn('combined');builder=lambda seed:SmoothedCatBoost(seed,CONFIGS['depth6'])
        elif name in VARIANTS:feature=lambda r:features(r,name);builder=SmoothedClassifier
        else:feature=None;builder=None
        x={r:feature(r).astype(np.float32) for r in range(10)} if feature else None
        if x is not None:
            for r in x:assert len(x[r])==len(y[r]) and np.isfinite(x[r]).all()
        for fold in CONFIG['folds']:
            tick=time.time();seed=CONFIG['seed']+fold['fold'];cal=fold['calibration'];val=fold['validation']
            if builder:
                X=np.concatenate([x[r] for r in fold['fit']]);Y=np.concatenate([y[r] for r in fold['fit']])
                idx=np.random.default_rng(seed).choice(len(Y),min(len(Y),CONFIG['max_fit_seconds']),replace=False)
                model=builder(seed);base=getattr(model,'model',model)
                settings.append(dict(fold=fold['fold'],seed=seed,class_name=type(base).__name__,params=base.get_params(),fit_available_seconds=len(Y),fit_sample_seconds=len(idx),fit_positive_seconds=int(Y[idx].sum()),sample_index_sha256=hashlib.sha256(idx.tobytes()).hexdigest()))
                with warnings.catch_warnings(record=True) as caught,threadpool_limits(limits=2):
                    warnings.simplefilter('always');model.fit(X[idx],Y[idx]);scores={r:model.predict_proba(x[r])[:,1] for r in cal+val}
                warns.extend(dict(fold=fold['fold'],category=w.category.__name__,message=str(w.message)) for w in caught)
                del X,Y,model
            else:
                components=['hgb_control','catboost_control'] if name=='ensemble_control' else [name.removesuffix('_blend'),'catboost_control']
                scores={}
                for r in cal+val:
                    parts=[]
                    for comp in components:
                        with np.load(CACHE/f'{comp}_fold{fold["fold"]}_night{r}.npz') as z:
                            assert np.array_equal(z['target'],y[r]);parts.append(z['score'])
                    scores[r]=(parts[0]+parts[1])/2
                settings.append(dict(fold=fold['fold'],seed=seed,components=components,weights=[.5,.5],fit_sample_seconds=60000,smoothing='Average components each smoothed5, equivalent to smooth5 after average.'))
            for r,s in scores.items():
                assert len(s)==len(y[r]) and np.isfinite(s).all()
                np.savez_compressed(CACHE/f'{name}_fold{fold["fold"]}_night{r}.npz',score=s,target=y[r])
            cal_y=np.concatenate([y[r] for r in cal]);cal_s=np.concatenate([scores[r] for r in cal])
            cutoff,details=calibration_details(cal_y,cal_s)
            parts=[]
            for r in val:
                s=scores[r];part=pd.DataFrame(dict(record=r,second=np.arange(len(s)),fold=fold['fold'],target=y[r],score=s,prediction=(s>=cutoff).astype(np.int8),threshold=cutoff));parts.append(part);frames.append(part)
            ff=pd.concat(parts,ignore_index=True)
            folds.append(dict(**fold,seed=seed,threshold=cutoff,fit_sample_seconds=60000,calibration_reliability=details,elapsed_seconds=time.time()-tick,**metrics(ff.target.to_numpy(),ff.prediction.to_numpy(),ff.score.to_numpy())))
            print(name,'fold',fold['fold'],'f1',folds[-1]['f1'],'cutoff',cutoff,flush=True)
        frame=pd.concat(frames,ignore_index=True).sort_values(['record','second']);assert len(frame)==281520 and not frame.duplicated(['record','second']).any()
        frame.to_csv(OUT/f'{name}_predictions.csv',index=False)
        result=dict(name=name,status='complete',**provenance,params=dict(protocol_version='cv_v1',variant=name,feature_count=x[0].shape[1] if x else (502 if name=='ensemble_control' else 646),estimator_settings=settings,smoothing_seconds=1 if name in ('rf72_control','contextual_hgb_control') else 5),folds=folds,pooled=metrics(frame.target.to_numpy(),frame.prediction.to_numpy(),frame.score.to_numpy()),per_night={str(r):metrics(f.target.to_numpy(),f.prediction.to_numpy(),f.score.to_numpy()) for r,f in frame.groupby('record')},warnings=warns,elapsed_seconds=time.time()-started)
        result_path.write_text(json.dumps(result,indent=2)+'\n');print('COMPLETE',name,result['pooled'],flush=True)
        del x
    (OUT/'status.json').write_text(json.dumps(dict(status='complete',**provenance),indent=2)+'\n')

if __name__=='__main__':
    if '--self-check' in sys.argv:self_check();print('Self-check passed')
    else:
        try:main()
        except Exception:
            OUT.mkdir(parents=True,exist_ok=True)
            with (OUT/'failures.jsonl').open('a') as f:f.write(json.dumps(dict(timestamp=time.time(),error=traceback.format_exc()))+'\n')
            raise
