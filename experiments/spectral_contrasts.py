"""Fixed spectral contrasts; reuse unchanged V1 spectral evaluator helpers."""
from spectral_windows import *
from multiscale import exclusive_past

OUT=ROOT/'reports/spectral_contrasts'
CACHE=OUT/'cache'
FROZEN=ROOT/'reports/spectral_windows'
VARIANTS=('contrast','raw_contrast','normalized_contrast')
SPECS=VARIANTS+tuple(v+'_blend' for v in VARIANTS)


def contrast(raw):
    lagged=np.concatenate([np.repeat(raw[:1],4,axis=0),raw])[:len(raw)]
    return raw-exclusive_past(lagged,30)


def features(record,variant):
    path=CACHE/f'{variant}_features_night{record}.npy'
    if path.exists():return np.load(path)
    x=np.load(FROZEN/'cache'/f'welch4_features_night{record}.npy')
    assert x.shape==(len(load_y(record)),646) and np.isfinite(x).all()
    base=x[:,:502];raw=x[:,502:574];delta=contrast(raw)
    if variant=='contrast':pieces=[delta,robust_night(delta)]
    elif variant=='raw_contrast':pieces=[raw,delta]
    else:pieces=[x[:,574:],robust_night(delta)]
    result=np.column_stack([base,*pieces]).astype(np.float32)
    assert result.shape==x.shape and np.isfinite(result).all()
    np.save(path,result);return result


def self_check():
    from spectral_windows import self_check as original_check
    original_check()
    a=np.arange(80*3,dtype=np.float32).reshape(80,3)
    expected=np.array([a[t]-np.mean(a[np.maximum(np.arange(t-34,t-4),0)],axis=0) for t in range(len(a))])
    assert np.allclose(contrast(a),expected)
    assert np.array_equal(contrast(np.ones((80,3),dtype=np.float32)),np.zeros((80,3)))
    b=a.copy();b[40]+=100
    assert np.array_equal(contrast(a)[:40],contrast(b)[:40])
    assert np.allclose(contrast(a)[41:45],contrast(b)[41:45])
    assert not np.allclose(contrast(a)[45],contrast(b)[45])


def main():
    self_check();OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(exist_ok=True)
    sources={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),ROOT/'experiments/supervised.py',ROOT/'experiments/multiscale.py',ROOT/'experiments/normalized_catboost.py',ROOT/'src/beacon/evaluation.py',ROOT/'experiments/spectral_windows.py',OUT/'PLAN.md']}
    provenance=dict(protocol=CONFIG,protocol_sha256=hashlib.sha256(json.dumps(CONFIG,sort_keys=True).encode()).hexdigest(),protocol_file_sha256=digest(ROOT/'configs/cv.json'),source_hashes=sources,versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,catboost=catboost.__version__),threads=2,sources_plan='reports/spectral_contrasts/PLAN.md',frozen_controls_manifest_sha256=digest(OUT/'frozen_controls.json'),normalization='Original offline label-free whole-night median/IQR; same transform for appended72 contrasts or original relative bandpowers; trailing30 reference lag4, first-row padding, minIQR.05 clip[-12,12]. Complete-record future information retained.',selection='Preregistered fixed variants; reused validation nights are exploratory development data.')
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
        result=dict(name=name,status='complete',**provenance,params=dict(protocol_version='cv_v1',variant=name,feature_count=646,estimator_settings=settings,smoothing_seconds=5),folds=folds,pooled=metrics(frame.target.to_numpy(),frame.prediction.to_numpy(),frame.score.to_numpy()),per_night={str(r):metrics(f.target.to_numpy(),f.prediction.to_numpy(),f.score.to_numpy()) for r,f in frame.groupby('record')},warnings=warns,elapsed_seconds=time.time()-started)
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
