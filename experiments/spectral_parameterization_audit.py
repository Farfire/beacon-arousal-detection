"""Label-free FOOOF feasibility; no classifier, labels, threshold or test recordings."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'
from pathlib import Path
import sys, json, hashlib, platform, time, warnings, traceback
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/spectral_parameterization'
CACHE = OUT/'cache'
sys.path.insert(0, str(CACHE/'vendor'))
with warnings.catch_warnings(record=True) as import_warnings:
    warnings.simplefilter('always')
    import fooof
    from fooof import FOOOF
import numpy as np
import scipy

SOURCE = ROOT.parent/'spectral-slope'
VARIANTS = {'fixed_3_30':('fixed',30), 'fixed_3_25':('fixed',25), 'knee_3_30':('knee',30)}
PEAKS = dict(peak_width_limits=[1,8],max_n_peaks=6,min_peak_height=.1,peak_threshold=2,verbose=False)

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write(p, v):
    p.write_text(json.dumps(clean(v),indent=2,allow_nan=False)+'\n')

def clean(v):
    if isinstance(v, np.ndarray): return clean(v.tolist())
    if isinstance(v,(list,tuple)): return [clean(x) for x in v]
    if isinstance(v,dict): return {k:clean(x) for k,x in v.items()}
    if isinstance(v,(np.integer,np.floating,np.bool_)): v=v.item()
    if isinstance(v,float) and not np.isfinite(v): return str(v)
    return v

def fit(f,p,variant):
    mode, upper = VARIANTS[variant]
    if f.ndim!=1 or p.shape!=f.shape or len(f)<3 or not np.isfinite(f).all() or not np.allclose(np.diff(f),.25,rtol=0,atol=1e-12):
        raise ValueError('Expected uniformly spaced .25Hz frequency/power vectors')
    keep=(f>=3)&(f<=upper)
    if keep.sum()!=int((upper-3)/.25)+1 or not np.isfinite(p[keep]).all() or (p[keep]<=0).any():
        raise ValueError('Missing band, nonfinite or nonpositive power')
    fm=FOOOF(**PEAKS,aperiodic_mode=mode)
    fm.set_debug_mode(True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fm.fit(f[keep],p[keep])
    ap=fm.aperiodic_params_
    finite=bool(np.isfinite(ap).all() and np.isfinite(fm.fooofed_spectrum_).all() and np.isfinite(fm.r_squared_) and np.isfinite(fm.error_))
    row=dict(exponent=float(ap[-1]) if finite else None, aperiodic=clean(ap), peaks=clean(fm.peak_params_),
             r_squared=float(fm.r_squared_) if finite else None, mae=float(fm.error_) if finite else None,
             finite=finite, good=finite and fm.r_squared_>=.9 and fm.error_<=.1,
             warnings=[dict(category=w.category.__name__,message=str(w.message)) for w in caught])
    return row,fm

def synthetic():
    f=np.arange(.25,50.25,.25)
    base=-2.5*np.log10(f)
    peaks=.6*np.exp(-.5*((f-10)/1)**2)+.4*np.exp(-.5*((f-20)/1.5)**2)
    rng=np.random.default_rng(42)
    cases={'pure':base,'two_peaks':base+peaks,'knee_two_peaks':-np.log10(25+f**2.5)+peaks,
           'broad_edges':base+.7*np.exp(-.5*((f-4)/3)**2)+.7*np.exp(-.5*((f-29)/3)**2),
           'filtered_two_peaks':base+peaks-np.log10(1+(f/35)**16),
           'noisy_two_peaks':base+peaks+rng.normal(0,.05,len(f))}
    rows={}; fits={}
    for name,y in cases.items():
        rows[name]={}
        for variant in VARIANTS:
            try:
                rows[name][variant],fm=fit(f,10**y,variant)
                fits[name,variant]=fm
            except Exception as e:
                rows[name][variant]=dict(finite=False,good=False,error=repr(e))
    gain,_=fit(f,10**cases['two_peaks']*1e-12,'fixed_3_30')
    pure_error=abs(rows['pure']['fixed_3_30']['exponent']-2.5)
    peak_error=abs(rows['two_peaks']['fixed_3_30']['exponent']-2.5)
    gain_delta=abs(gain['exponent']-rows['two_peaks']['fixed_3_30']['exponent'])
    invalid=0
    for bad in [np.zeros_like(f),-np.ones_like(f),np.full_like(f,np.nan),np.full_like(f,np.inf)]:
        try: fit(f,bad,'fixed_3_30')
        except ValueError: invalid+=1
    try: fit(f+np.sin(f)*.01,10**base,'fixed_3_30')
    except ValueError: invalid+=1
    assert invalid==5
    checks=dict(pure_exponent_error=pure_error,two_peak_exponent_error=peak_error,gain_exponent_change=gain_delta,invalid_inputs_rejected=invalid,
                passed=bool(pure_error<=.2 and peak_error<=.2 and gain_delta<=1e-5))
    # Plot only synthetic data. No real individual spectra are published.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(12,3.7),sharey=True)
    for ax,name in zip(axes,['two_peaks','broad_edges','filtered_two_peaks']):
        keep=(f>=3)&(f<=30)
        ax.plot(f[keep],cases[name][keep],color='black',label='Simulated spectrum')
        ax.plot(f[keep],base[keep],'--',label='Known unfiltered background')
        fm=fits[name,'fixed_3_30']
        ax.plot(fm.freqs,fm._ap_fit,label='Estimated background')
        ax.set_title(name.replace('_',' ')); ax.set_xlabel('Frequency (Hz)'); ax.grid(alpha=.2)
    axes[0].set_ylabel('log10 power (arbitrary units)')
    axes[-1].legend(fontsize=7)
    fig.suptitle('Synthetic examples: peak separation does not guarantee an unbiased background')
    fig.tight_layout(); fig.savefig(OUT/'synthetic.png',dpi=160); plt.close(fig)
    return rows,checks

def summary(rows):
    ex=np.array([r['exponent'] for r in rows if r['finite']])
    return dict(spectra=len(rows),finite=sum(r['finite'] for r in rows),good=sum(r['good'] for r in rows),
                good_fraction=sum(r['good'] for r in rows)/len(rows),exceptions=sum('error' in r for r in rows),
                warning_count=sum(len(r.get('warnings',[])) for r in rows),
                exponent_quantiles=np.quantile(ex,[0,.1,.5,.9,1]).tolist() if len(ex) else None,
                median_r_squared=float(np.median([r['r_squared'] for r in rows if r['finite']])) if len(ex) else None,
                median_mae=float(np.median([r['mae'] for r in rows if r['finite']])) if len(ex) else None)

def main():
    tick=time.time(); CACHE.mkdir(parents=True,exist_ok=True)
    provenance=json.loads((SOURCE/'reports/spectral_slope/audit.json').read_text())
    verified=json.loads((SOURCE/'reports/spectral_slope/verification.json').read_text())
    assert verified['status']=='passed' and verified['audit_sha256']==sha(SOURCE/'reports/spectral_slope/audit.json')
    for p,h in provenance['source_hashes'].items(): assert sha(SOURCE/p)==h
    assert sha(ROOT/'configs/cv.json')==provenance['source_hashes']['configs/cv.json']
    assert fooof.__version__=='1.1.1'
    license_path=CACHE/'vendor/fooof-1.1.1.dist-info/LICENSE'
    assert 'Apache License' in license_path.read_text()
    sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),OUT/'PLAN.md',ROOT/'configs/cv.json']}
    package_hashes={str(p.relative_to(CACHE)):sha(p) for p in sorted((CACHE/'vendor').rglob('*.py'))}
    for p in [license_path,CACHE/'vendor/fooof-1.1.1.dist-info/METADATA',CACHE/'wheels/fooof-1.1.1-py3-none-any.whl']: package_hashes[str(p.relative_to(CACHE))]=sha(p)
    sample=FOOOF(**PEAKS,aperiodic_mode='fixed')
    defaults={k:clean(v) for k,v in vars(sample).items() if k.startswith('_') and not callable(v)}
    syn,checks=synthetic()
    rows=[]; cache_hashes={}; per_night=[]
    if checks['passed']:
        for night in range(10):
            pth=SOURCE/'reports/spectral_slope/cache'/f'night{night}.npz'
            cache_hashes[pth.name]=sha(pth)
            assert cache_hashes[pth.name]==provenance['cache_hashes'][pth.name]
            with np.load(pth) as z:
                f=z['frequency']; power=z['power'][:,:8]; starts=z['starts']
            assert power.shape==(32,8,501) and starts.tolist()==provenance['sample_starts_seconds'][str(night)]
            nightrows=[]; saved={}
            for variant in VARIANTS:
                models=[]; background=[]
                for block in range(32):
                    for channel in range(8):
                        try:
                            r,fm=fit(f,power[block,channel],variant)
                            models.append(fm.fooofed_spectrum_); background.append(fm._ap_fit)
                        except Exception as e:
                            r=dict(finite=False,good=False,exponent=None,error=repr(e),warnings=[])
                            size=int((VARIANTS[variant][1]-3)/.25)+1
                            models.append(np.full(size,np.nan)); background.append(np.full(size,np.nan))
                        r.update(night=night,block=block,channel=channel,start_second=int(starts[block]),variant=variant)
                        nightrows.append(r)
                saved[variant+'_model']=np.array(models); saved[variant+'_background']=np.array(background)
            np.savez_compressed(CACHE/f'fits_night{night}.npz',**saved)
            write(CACHE/f'fits_night{night}.json',nightrows)
            rows.extend(nightrows)
            per_night.append(dict(night=night,variants={v:summary([r for r in nightrows if r['variant']==v]) for v in VARIANTS}))
            print('AUDITED',night,flush=True)
    full=[r for r in rows if r['variant']=='fixed_3_30']
    trim=[r for r in rows if r['variant']=='fixed_3_25']
    paired=np.array([abs(a['exponent']-b['exponent']) if a['finite'] and b['finite'] else np.inf for a,b in zip(full,trim)])
    stable=float(np.mean(paired<=.25)) if len(paired) else 0
    sums={v:summary([r for r in rows if r['variant']==v]) for v in VARIANTS} if rows else {}
    quality=sums.get('fixed_3_30',{}).get('good_fraction',0)
    passed=checks['passed'] and quality>=.95 and stable>=.9
    audit=dict(status='complete',decision='separate_predictive_plan_required' if passed else 'stop_classifier_feasibility_gate',
               classifier_models=0,spectral_fits=len(rows),submissions=0,labels_read=False,test_recordings_read=False,
               synthetic=syn,synthetic_checks=checks,aggregate=sums,per_night=per_night,
               gates=dict(heuristic_not_universal=True,quality_required=.95,quality_observed=quality,stable_required=.9,stable_observed=stable,
                          exponent_delta_limit=.25,paired_delta_quantiles=np.quantile(paired[np.isfinite(paired)],[0,.5,.9,1]).tolist() if np.isfinite(paired).any() else None,passed=bool(passed)),
               settings=dict(variants=VARIANTS,peaks=PEAKS,resolved_private_defaults=defaults,welch=provenance['settings']['welch'],
                             block_seconds=30,blocks_per_night=32,nights=list(range(10)),channels=list(range(8)),threads=2,synthetic_seed=42),
               source_hashes=sources,producer_audit_sha256=sha(SOURCE/'reports/spectral_slope/audit.json'),input_cache_hashes=cache_hashes,
               package_hashes=package_hashes,output_cache_hashes={p.name:sha(p) for p in sorted(CACHE.glob('fits_night*'))},
               versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,fooof=fooof.__version__),
               import_warnings=[dict(category=w.category.__name__,message=str(w.message)) for w in import_warnings],
               elapsed_seconds=time.time()-tick,
               limits=['No predictive metrics: no classifiers/labels/test data. All fits use reused label-free train spectra.',
                       'Unknown acquisition transfer function; positive power/good R2 do not establish neural origins or unbiased exponents.',
                       '30s average and4s Welch windows have untested temporal suitability for brief arousals.',
                       'FOOOF suppresses some SciPy warnings internally; recorded warnings are emitted warnings only.',
                       'Private/default solver settings and all package Python sources fingerprinted; no default changes.'])
    write(OUT/'audit.json',audit)
    print(json.dumps(clean(dict(gates=audit['gates'],aggregate=sums,elapsed_seconds=audit['elapsed_seconds'])),indent=2))

if __name__=='__main__':
    try: main()
    except Exception:
        CACHE.mkdir(parents=True,exist_ok=True)
        with (CACHE/'failures.jsonl').open('a') as h: h.write(json.dumps(dict(timestamp=time.time(),error=traceback.format_exc()))+'\n')
        raise
