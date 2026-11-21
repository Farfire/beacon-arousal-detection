"""Audit complete spectral ablation predictions, calibration and matched controls."""
from spectral_windows import *


def check_metrics(saved,frame):
    actual=metrics(frame.target.to_numpy(),frame.prediction.to_numpy(),frame.score.to_numpy())
    for key,value in actual.items():assert np.isclose(saved[key],value,rtol=1e-12,atol=1e-12),(key,saved[key],value)


def main():
    self_check();checks=[]
    y={r:load_y(r) for r in range(10)}
    expected_controls={'rf72_control':.18404819968440683,'contextual_hgb_control':.5800728872997318,'hgb_control':.7432950191570882,'catboost_control':.7416580247666688,'ensemble_control':.7472876788058876}
    # Independent Welch identity: an8s record has three4s periodic-Hann segments.
    signal=np.sin(2*np.pi*10*np.arange(3000)/250)+.1*np.cos(2*np.pi*20*np.arange(3000)/250)
    padded=np.pad(signal,(875,875),mode='edge');window=padded[4*250:4*250+2000]
    f,p=welch(window,fs=250,window=get_window('hann',1000),nperseg=1000,noverlap=500,nfft=1000)
    from scipy.signal import periodogram
    pp=np.mean([periodogram(window[i:i+1000],fs=250,window=get_window('hann',1000),detrend='constant',scaling='density')[1] for i in (0,500,1000)],axis=0)
    assert np.allclose(p,pp)
    for name in SPECS:
        path=OUT/f'{name}.json';result=json.loads(path.read_text())
        assert result['status']=='complete' and not result['warnings'],name
        assert result['protocol']==CONFIG and result['protocol_sha256']==hashlib.sha256(json.dumps(CONFIG,sort_keys=True).encode()).hexdigest()
        assert result['protocol_file_sha256']==digest(ROOT/'configs/cv.json')
        for rel,sha in result['source_hashes'].items():assert digest(ROOT/rel)==sha,rel
        frame=pd.read_csv(OUT/f'{name}_predictions.csv',float_precision='round_trip')
        assert len(frame)==281520 and not frame.duplicated(['record','second']).any()
        assert set(frame.prediction.unique())<={0,1} and np.isfinite(frame.score).all()
        for r,part in frame.groupby('record'):
            assert np.array_equal(part.second,np.arange(len(y[r]))) and np.array_equal(part.target,y[r])
            check_metrics(result['per_night'][str(r)],part)
        check_metrics(result['pooled'],frame)
        for fold,settings in zip(result['folds'],result['params']['estimator_settings']):
            expected=CONFIG['folds'][fold['fold']]
            assert all(fold[k]==expected[k] for k in ('fit','calibration','validation'))
            assert fold['seed']==42+fold['fold'] and settings['seed']==fold['seed']
            if 'sample_index_sha256' in settings:
                yy=np.concatenate([y[r] for r in fold['fit']]);idx=np.random.default_rng(fold['seed']).choice(len(yy),60000,replace=False)
                assert hashlib.sha256(idx.tobytes()).hexdigest()==settings['sample_index_sha256']
                assert settings['fit_available_seconds']==len(yy) and settings['fit_positive_seconds']==int(yy[idx].sum())
            part=frame[frame.fold==fold['fold']];assert set(part.record.unique())==set(fold['validation'])
            check_metrics(fold,part)
            assert np.array_equal(part.prediction,(part.score>=fold['threshold']).astype(np.int8))
            assert np.all(part.threshold==fold['threshold'])
            cal_y=[];cal_s=[]
            for r in fold['calibration']+fold['validation']:
                with np.load(CACHE/f'{name}_fold{fold["fold"]}_night{r}.npz') as z:
                    assert np.array_equal(z['target'],y[r]) and np.isfinite(z['score']).all()
                    if r in fold['calibration']:cal_y.append(z['target'].copy());cal_s.append(z['score'].copy())
                    else:assert np.array_equal(part[part.record==r].score,z['score'])
                    if name=='ensemble_control' or name.endswith('_blend'):
                        components=settings['components']
                        with np.load(CACHE/f'{components[0]}_fold{fold["fold"]}_night{r}.npz') as a,np.load(CACHE/f'{components[1]}_fold{fold["fold"]}_night{r}.npz') as b:
                            assert np.array_equal(z['score'],(a['score']+b['score'])/2)
            cy=np.concatenate(cal_y);cs=np.concatenate(cal_s);cutoff,detail=calibration_details(cy,cs)
            assert cutoff==fold['threshold']==calibrate(cy,cs)
            assert detail==fold['calibration_reliability']
        if name in expected_controls:assert np.isclose(result['pooled']['f1'],expected_controls[name],rtol=0,atol=1e-14),(name,result['pooled']['f1'])
        checks.append(dict(name=name,prediction_sha256=digest(OUT/f'{name}_predictions.csv'),rows=len(frame),pooled_f1=result['pooled']['f1']))
    # Cache reproducibility: recompute first feature sample after independent padding.
    feature_checks=[]
    for variant in VARIANTS:
        for record in range(10):
            x=np.load(CACHE/f'{variant}_features_night{record}.npy',mmap_mode='r')
            assert x.shape==(len(y[record]),646) and np.isfinite(x).all()
            base=feature_fn('combined')(record);assert np.array_equal(x[:,:502],base)
            assert np.array_equal(x[:,574:],robust_night(x[:,502:574]))
            feature_checks.append(dict(variant=variant,night=record,sha256=digest(CACHE/f'{variant}_features_night{record}.npy')))
    defaults=json.loads((OUT/'catboost_resolved_defaults.json').read_text())
    assert defaults['status']=='passed' and len(defaults['folds'])==3
    assert defaults['script_sha256']==digest(ROOT/'experiments/spectral_windows_catboost_defaults.py')
    assert defaults['control_result_sha256']==digest(OUT/'catboost_control.json')
    assert all(f['exact_score_match'] for f in defaults['folds'])
    audit=dict(additional_identical_defaults_audit_refits=3,status='passed',result_count=len(checks),trained_fold_models=21,checks=checks,feature_checks=feature_checks,script_sha256=digest(Path(__file__)),preregistration_plan_sha256=digest(OUT/'PLAN.md'),matched_controls='All five originalV1 pooledF1 values reproduced to1e-14; no protocol change.',calibration='Calibration-only201grid and shared calibrate agree; thirds are descriptive, not independent-night reliability evidence.')
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');print('AUDIT PASSED',len(checks),'results',flush=True)

if __name__=='__main__':main()
