"""Independent arithmetic audit of saved FOOOF outputs; no fitter import or rerun."""
from pathlib import Path
import hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/spectral_parameterization'
CACHE=OUT/'cache'
SOURCE=ROOT.parent/'spectral-slope'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
a=json.loads((OUT/'audit.json').read_text())
for p,h in a['source_hashes'].items(): assert sha(ROOT/p)==h
for p,h in a['package_hashes'].items(): assert sha(CACHE/p)==h
for p,h in a['output_cache_hashes'].items(): assert sha(CACHE/p)==h
primary=[]; trimmed=[]; counts={}; total=0; bg_total=0
for night in range(10):
    source=SOURCE/'reports/spectral_slope/cache'/f'night{night}.npz'
    assert sha(source)==a['input_cache_hashes'][source.name]
    with np.load(source) as z: f=z['frequency']; p=z['power'][:,:8].reshape(256,501); starts=z['starts']
    rows=json.loads((CACHE/f'fits_night{night}.json').read_text())
    models=np.load(CACHE/f'fits_night{night}.npz')
    assert len(rows)==768
    per=a['per_night'][night]
    for variant,(mode,hi) in a['settings']['variants'].items():
        rr=[r for r in rows if r['variant']==variant]
        assert len(rr)==256
        keep=(f>=3)&(f<=hi); hz=f[keep]
        assert keep.sum()==int((hi-3)*4+1)
        good=finite=errors=warning_count=0; exps=[]; quality=[]; maes=[]
        for i,r in enumerate(rr):
            assert r['night']==night and r['block']==i//8 and r['channel']==i%8 and r['start_second']==starts[i//8]
            warning_count+=len(r['warnings'])
            if 'error' in r: errors+=1
            model=models[variant+'_model'][i]; bg=models[variant+'_background'][i]
            if r['finite']:
                assert np.isfinite(model).all() and np.isfinite(bg).all()
                y=np.log10(p[i,keep]); mae=float(np.mean(np.abs(y-model)))
                x=y-y.mean(); m=model-model.mean()
                rsq=float((np.dot(x,m)**2)/(np.dot(x,x)*np.dot(m,m)))
                assert np.isclose(mae,r['mae'],rtol=1e-11,atol=1e-12)
                assert np.isclose(rsq,r['r_squared'],rtol=1e-11,atol=1e-12)
                ap=r['aperiodic']; assert ap[-1]==r['exponent']
                if mode=='fixed': expected=ap[0]-ap[1]*np.log10(hz)
                else:
                    assert (ap[1]+hz**ap[2]>0).all()
                    expected=ap[0]-np.log10(ap[1]+hz**ap[2])
                assert np.allclose(bg,expected,rtol=1e-11,atol=1e-11)
                isgood=rsq>=.9 and mae<=.1
                assert r['good']==isgood
                good+=isgood; finite+=1; total+=1; bg_total+=1
                exps.append(ap[-1]); quality.append(rsq); maes.append(mae)
            else: assert not r['good']
        vals=per['variants'][variant]
        assert (vals['good'],vals['finite'],vals['exceptions'],vals['warning_count'])==(good,finite,errors,warning_count)
        assert vals['good_fraction']==good/256
        if finite:
            assert np.allclose(vals['exponent_quantiles'],np.quantile(exps,[0,.1,.5,.9,1]),rtol=0,atol=1e-12)
            assert np.isclose(vals['median_mae'],np.median(maes),atol=1e-12)
            assert np.isclose(vals['median_r_squared'],np.median(quality),atol=1e-12)
        prev=counts.setdefault(variant,[0,0,0,0])
        for j,n in enumerate([good,finite,errors,warning_count]): prev[j]+=int(n)
        if variant=='fixed_3_30': primary.extend(rr)
        if variant=='fixed_3_25': trimmed.extend(rr)
assert len(primary)==len(trimmed)==2560
for v,vals in a['aggregate'].items():
    assert [vals[k] for k in ['good','finite','exceptions','warning_count']]==counts[v]
    assert vals['spectra']==2560 and vals['good_fraction']==counts[v][0]/2560
paired=np.array([abs(x['exponent']-y['exponent']) if x['finite'] and y['finite'] else np.inf for x,y in zip(primary,trimmed)])
quality=counts['fixed_3_30'][0]/2560
stable=float(np.count_nonzero(paired<=.25)/2560)
assert a['gates']['quality_observed']==quality and a['gates']['stable_observed']==stable
passed=bool(a['synthetic_checks']['passed'] and quality>=.95 and stable>=.9)
assert passed==a['gates']['passed']
assert a['decision']==('separate_predictive_plan_required' if passed else 'stop_classifier_feasibility_gate')
assert a['classifier_models']==a['submissions']==0 and not a['labels_read'] and not a['test_recordings_read']
result=dict(status='passed',audit_sha256=sha(OUT/'audit.json'),verifier_sha256=sha(Path(__file__)),
            cached_nights=10,attempted_spectral_fits=7680,independent_metric_recomputations=total,
            independent_background_equations=bg_total,paired_sensitivity_checks=2560,
            source_package_input_output_hashes_checked=True,classifier_models=0,labels_read=False,
            per_night_sensitivity=[dict(night=n,stable_pairs=int(np.count_nonzero(paired[n*256:(n+1)*256]<=.25)),
                                       pairs=256,stable_fraction=float(np.mean(paired[n*256:(n+1)*256]<=.25))) for n in range(10)])
(OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
