"""Fixed EEG median/spread ablation; reuse unchanged V1 evaluator helpers."""
from spectral_windows import *
from multiscale import exclusive_past

OUT=ROOT/'reports/mastoid_pooling'
CACHE=OUT/'cache'
FROZEN=ROOT/'reports/spectral_windows'
VARIANTS=('mastoid','mastoid_raw','mastoid_context')
SPECS=VARIANTS+tuple(v+'_blend' for v in VARIANTS)


def mastoid_summary(block):
    eeg=block.reshape(len(block),12,10)[:,[0,1,3,6,7],:]
    lo,hi=np.quantile(eeg,[.25,.75],axis=1,method='linear')
    return np.column_stack([np.median(eeg,axis=1),hi-lo]).astype(np.float32)


def additions(base,variant):
    group=mastoid_summary(base[:,:120]);pieces=[group]
    if variant=='mastoid_raw':pieces.append(mastoid_summary(base[:,126:246]))
    elif variant=='mastoid_context':
        for seconds in (5,30):
            past=exclusive_past(group,seconds)
            future=exclusive_past(group[::-1],seconds)[::-1]
            pieces.extend([past,future,group-past,group-future])
    else:assert variant=='mastoid'
    return np.column_stack(pieces).astype(np.float32)


def features(record,variant):
    path=CACHE/f'{variant}_features_night{record}.npy'
    if path.exists():
        result=np.load(path)
        assert result.shape==(len(load_y(record)),dict(mastoid=522,mastoid_raw=542,mastoid_context=682)[variant]) and np.isfinite(result).all()
        return result
    old=np.load(FROZEN/'cache'/f'welch4_features_night{record}.npy')
    base=old[:,:502]
    assert np.array_equal(base,feature_fn('combined')(record))
    result=np.column_stack([base,additions(base,variant)]).astype(np.float32)
    assert result.shape==(len(load_y(record)),dict(mastoid=522,mastoid_raw=542,mastoid_context=682)[variant])
    assert np.isfinite(result).all()
    np.save(path,result);return result


def self_check():
    from spectral_windows import self_check as original_check
    original_check()
    channels=pd.read_csv(DATA/'channels.csv').sort_values('index')
    assert channels.iloc[[0,1,3,6,7]]['name'].tolist()==['C3_M2','C4_M1','F3_M2','O1_M2','O2_M1']
    block=np.repeat(np.arange(12,dtype=np.float32)[None,:,None],80*10,axis=0).reshape(80,10,12).transpose(0,2,1).reshape(80,120)
    # Each channel's ten values equal its index; Selected channel indices0,1,3,6,7 give median3 and IQR5.
    assert np.all(mastoid_summary(block)[:,:10]==3)
    assert np.all(mastoid_summary(block)[:,10:]==5)
    spike=np.zeros((80,12,10),dtype=np.float32);spike[:,0,:]=1000
    assert np.array_equal(mastoid_summary(spike.reshape(80,120)),np.zeros((80,20)))
    distinct=np.arange(12,dtype=np.float32)[None,:,None]*10+np.arange(10,dtype=np.float32)[None,None,:]
    distinct=np.repeat(distinct,80,axis=0)
    distinct[:,[2,4,5,8,9,10,11],:]=1e6
    expected=np.column_stack([30+np.arange(10)[None,:],np.full((1,10),50)])
    assert np.array_equal(mastoid_summary(distinct.reshape(80,120)),np.repeat(expected,80,axis=0))
    assert mastoid_summary(block).dtype==np.float32
    base=np.zeros((80,502),dtype=np.float32);base[:,:120]=block;base[:,126:246]=2*block
    assert np.all(additions(base,'mastoid_raw')[:,:10]==3)
    assert np.all(additions(base,'mastoid_raw')[:,10:20]==5)
    assert np.all(additions(base,'mastoid_raw')[:,20:30]==6)
    assert np.all(additions(base,'mastoid_raw')[:,30:]==10)
    for variant,n in [('mastoid',20),('mastoid_raw',40),('mastoid_context',180)]:
        assert additions(base,variant).shape==(80,n)
    ramp=np.repeat(np.arange(80,dtype=np.float32)[:,None],502,axis=1)
    extra=additions(ramp,'mastoid_context');g=mastoid_summary(ramp[:,:120])
    for i,w in enumerate((5,30)):
        past=np.array([g[np.maximum(np.arange(t-w,t),0)].mean(axis=0) for t in range(80)])
        future=np.array([g[np.minimum(np.arange(t+1,t+w+1),79)].mean(axis=0) for t in range(80)])
        assert np.allclose(extra[:,20+80*i:100+80*i],np.column_stack([past,future,g-past,g-future]))

    short=ramp[:3]
    extra=additions(short,'mastoid_context');g=mastoid_summary(short[:,:120])
    for i,w in enumerate((5,30)):
        past=np.array([g[np.maximum(np.arange(t-w,t),0)].mean(axis=0) for t in range(3)])
        future=np.array([g[np.minimum(np.arange(t+1,t+w+1),2)].mean(axis=0) for t in range(3)])
        assert np.allclose(extra[:,20+80*i:100+80*i],np.column_stack([past,future,g-past,g-future]))

def main():
    self_check();OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(exist_ok=True)
    sources={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),ROOT/'experiments/supervised.py',ROOT/'experiments/multiscale.py',ROOT/'experiments/normalized_catboost.py',ROOT/'src/beacon/evaluation.py',ROOT/'experiments/spectral_windows.py',ROOT/'beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data/channels.csv',OUT/'PLAN.md']}
    provenance=dict(protocol=CONFIG,protocol_sha256=hashlib.sha256(json.dumps(CONFIG,sort_keys=True).encode()).hexdigest(),protocol_file_sha256=digest(ROOT/'configs/cv.json'),source_hashes=sources,versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,catboost=catboost.__version__),threads=2,sources_plan='reports/mastoid_pooling/PLAN.md',frozen_controls_manifest_sha256=digest(OUT/'frozen_controls.json'),normalization='Original offline label-free whole-night median/IQR min.05 clip[-12,12]; median/IQR across five mastoid-referenced EEG derivations [0,1,3,6,7] using original normalized/raw blocks. Exclusive past/future5,30 within each night for context. Complete-record future information retained.',selection='Preregistered fixed variants; reused validation nights are exploratory development data.')
    (OUT/'status.json').write_text(json.dumps(dict(status='running',**provenance),indent=2)+'\n')
    y={r:load_y(r) for r in range(10)}
    for name in SPECS:
        result_path=OUT/f'{name}.json'
        if result_path.exists():
            old=json.loads(result_path.read_text());assert old['status']=='complete' and old['source_hashes']==sources
            print('RESUME complete',name,flush=True);continue
        started=time.time();frames=[];folds=[];warns=[];settings=[]
        if name in VARIANTS:feature=lambda r:features(r,name);builder=SmoothedClassifier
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
                components=[name.removesuffix('_blend'),'catboost_control']
                scores={}
                for r in cal+val:
                    parts=[]
                    for comp in components:
                        with np.load((FROZEN/'cache' if comp=='catboost_control' else CACHE)/f'{comp}_fold{fold["fold"]}_night{r}.npz') as z:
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
        result=dict(name=name,status='complete',**provenance,params=dict(protocol_version='cv_v1',variant=name,feature_count=dict(mastoid=522,mastoid_raw=542,mastoid_context=682)[name.removesuffix('_blend')],estimator_settings=settings,smoothing_seconds=5),folds=folds,pooled=metrics(frame.target.to_numpy(),frame.prediction.to_numpy(),frame.score.to_numpy()),per_night={str(r):metrics(f.target.to_numpy(),f.prediction.to_numpy(),f.score.to_numpy()) for r,f in frame.groupby('record')},warnings=warns,elapsed_seconds=time.time()-started)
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
