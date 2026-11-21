"""Recompute frozen and new metrics, calibration, coverage and provenance."""
from mastoid_pooling import *
from spectral_windows_audit import check_metrics

CONTROLS=('rf72_control','contextual_hgb_control','hgb_control','catboost_control','ensemble_control','welch4_blend')
EXPECTED=(.18404819968440683,.5800728872997318,.7432950191570882,.7416580247666688,.7472876788058876,.7542492012779553)


def audit_result(folder,name):
    result=json.loads((folder/f'{name}.json').read_text())
    assert result['status']=='complete' and not result['warnings']
    expected_versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,catboost=catboost.__version__)
    assert result['versions']==expected_versions
    assert result['protocol']==CONFIG and result['protocol_file_sha256']==digest(ROOT/'configs/cv.json')
    assert result['protocol_sha256']==hashlib.sha256(json.dumps(CONFIG,sort_keys=True).encode()).hexdigest()
    for rel,sha in result['source_hashes'].items():assert digest(ROOT/rel)==sha,rel
    frame=pd.read_csv(folder/f'{name}_predictions.csv',float_precision='round_trip')
    assert len(frame)==281520 and not frame.duplicated(['record','second']).any()
    assert set(frame.prediction.unique())<={0,1} and np.isfinite(frame.score).all()
    check_metrics(result['pooled'],frame)
    for r,f in frame.groupby('record'):
        assert np.array_equal(f.second,np.arange(len(load_y(r)))) and np.array_equal(f.target,load_y(r))
        check_metrics(result['per_night'][str(r)],f)
    for fold,setting in zip(result['folds'],result['params']['estimator_settings']):
        config=CONFIG['folds'][fold['fold']]
        assert all(fold[k]==config[k] for k in ('fit','calibration','validation'))
        assert fold['seed']==setting['seed']==42+fold['fold']
        f=frame[frame.fold==fold['fold']];assert set(f.record)==set(fold['validation'])
        check_metrics(fold,f)
        assert np.array_equal(f.prediction,(f.score>=fold['threshold']).astype(np.int8))
        assert np.all(f.threshold==fold['threshold'])
        yy=np.concatenate([load_y(r) for r in fold['fit']]);idx=np.random.default_rng(fold['seed']).choice(len(yy),60000,replace=False)
        if 'sample_index_sha256' in setting:
            assert setting['sample_index_sha256']==hashlib.sha256(idx.tobytes()).hexdigest()
            assert setting['fit_sample_seconds']==60000 and setting['fit_available_seconds']==len(yy)
            assert setting['fit_positive_seconds']==int(yy[idx].sum())
        cy=[];cs=[]
        for r in fold['calibration']+fold['validation']:
            p=folder/'cache'/f'{name}_fold{fold["fold"]}_night{r}.npz'
            with np.load(p) as z:
                assert np.array_equal(z['target'],load_y(r)) and np.isfinite(z['score']).all()
                if r in fold['calibration']:cy.append(z['target']);cs.append(z['score'])
                else:assert np.array_equal(f[f.record==r].score,z['score'])
                if name.endswith('_blend') and folder==OUT:
                    with np.load(CACHE/f'{name.removesuffix("_blend")}_fold{fold["fold"]}_night{r}.npz') as a,np.load(FROZEN/'cache'/f'catboost_control_fold{fold["fold"]}_night{r}.npz') as b:
                        assert np.array_equal(z['score'],(a['score']+b['score'])/2)
        cy=np.concatenate(cy);cs=np.concatenate(cs);cutoff,details=calibration_details(cy,cs)
        assert cutoff==fold['threshold']==calibrate(cy,cs) and details==fold['calibration_reliability']
    return dict(name=name,result_sha256=digest(folder/f'{name}.json'),prediction_sha256=digest(folder/f'{name}_predictions.csv'),pooled=result['pooled'],fold_f1=[f['f1'] for f in result['folds']])


def frozen():
    checks=[]
    for name,score in zip(CONTROLS,EXPECTED):
        c=audit_result(FROZEN,name);assert np.isclose(c['pooled']['f1'],score,rtol=0,atol=1e-14);checks.append(c)
    # Every reused feature file must match the audited source manifest.
    prior=json.loads((FROZEN/'audit.json').read_text());feature_hashes=[]
    for f in prior['feature_checks']:
        if f['variant']=='welch4':
            p=FROZEN/'cache'/f'welch4_features_night{f["night"]}.npy'
            assert digest(p)==f['sha256'];feature_hashes.append(f)
    assert len(feature_hashes)==10
    value=dict(status='passed',origin_branch='experiment/2026-11-18-spectral-windows',origin_commit='75390648dbd59171251c384aaa2e3677e938ecbf',reuse='Frozen audited controls, no new control fitting; unchangedV1 and exact executable source hashes.',checks=checks,feature_hashes=feature_hashes)
    if (OUT/'frozen_controls.json').exists():assert json.loads((OUT/'frozen_controls.json').read_text())==value
    else:(OUT/'frozen_controls.json').write_text(json.dumps(value,indent=2)+'\n')
    return value


def main():
    self_check();frozen();checks=[audit_result(OUT,n) for n in SPECS];feature_checks=[]
    for r in range(10):
        old=np.load(FROZEN/'cache'/f'welch4_features_night{r}.npy')
        for variant in VARIANTS:
            x=np.load(CACHE/f'{variant}_features_night{r}.npy');assert np.array_equal(x[:,:502],old[:,:502])
            assert np.array_equal(x[:,502:],additions(old[:,:502],variant))
            eeg=old[:,:120].reshape(len(old),12,10)[:,[0,1,3,6,7]]
            ordered=np.sort(eeg,axis=1)
            q=np.stack([ordered[:,1],ordered[:,3]])
            assert np.array_equal(x[:,502:512],np.median(eeg,axis=1))
            assert np.allclose(x[:,512:522],q[1]-q[0],rtol=0,atol=1e-6)
            if variant=='mastoid_raw':
                eeg=old[:,126:246].reshape(len(old),12,10)[:,[0,1,3,6,7]]
                ordered=np.sort(eeg,axis=1)
                q=np.stack([ordered[:,1],ordered[:,3]])
                assert np.array_equal(x[:,522:532],np.median(eeg,axis=1))
                assert np.allclose(x[:,532:542],q[1]-q[0],rtol=0,atol=1e-6)
            feature_checks.append(dict(night=r,variant=variant,sha256=digest(CACHE/f'{variant}_features_night{r}.npy')))
    defaults=json.loads((FROZEN/'catboost_resolved_defaults.json').read_text())
    assert defaults['status']=='passed' and all(f['exact_score_match'] for f in defaults['folds'])
    assert defaults['control_result_sha256']==digest(FROZEN/'catboost_control.json')
    audit=dict(catboost_resolved_defaults_sha256=digest(FROZEN/'catboost_resolved_defaults.json'),status='passed',trained_fold_models=9,new_result_count=6,frozen_control_count=6,checks=checks,feature_checks=feature_checks,script_sha256=digest(Path(__file__)),frozen_manifest_sha256=digest(OUT/'frozen_controls.json'),plan_sha256=digest(OUT/'PLAN.md'))
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');print('AUDIT PASSED',flush=True)

if __name__=='__main__':
    if '--frozen' in sys.argv:self_check();frozen();print('FROZEN AUDIT PASSED',flush=True)
    else:main()
