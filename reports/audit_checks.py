from pathlib import Path
import json,sys,hashlib
import numpy as np
import pandas as pd
from scipy.fft import rfft,rfftfreq
from sklearn.metrics import f1_score,precision_score,recall_score,average_precision_score
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'experiments'))
from beacon.evaluation import DATA,CONFIG
from wavelet_context import haar_energy
checks={'metric_checks':[],'cache_checks':[],'warnings':[]}
ys={r:np.load(DATA/f'target_{r}.npy') for r in range(10)}
fold_of={r:f['fold'] for f in CONFIG['folds'] for r in f['validation']}
assert sorted(fold_of)==list(range(10))
for f in CONFIG['folds']:
 a,b,c=map(set,[f['fit'],f['calibration'],f['validation']]);assert not(a&b or a&c or b&c)
for family in ['supervised','wavelet_context','references']:
 for path in (ROOT/'reports'/family).glob('*.json'):
  result=json.loads(path.read_text())
  if result.get('status')!='complete':continue
  frame=pd.read_csv(path.with_name(path.stem+'_predictions.csv'))
  assert len(frame)==281520 and not frame.duplicated(['record','second']).any()
  assert set(frame.record)==set(range(10))
  for r,night in frame.groupby('record'):
   assert np.array_equal(night.second,np.arange(len(ys[r])))
   assert np.array_equal(night.target,ys[r])
   assert set(night.fold)=={fold_of[r]}
   if 'threshold' in frame:
    assert np.array_equal(night.prediction,(night.score>=night.threshold).astype('int8'))
  for key,fun in [('f1',f1_score),('precision',precision_score),('recall',recall_score)]:
   assert abs(fun(frame.target,frame.prediction,zero_division=0)-result['pooled'][key])<1e-12
   for fold in result['folds']:
    sub=frame[frame.fold==fold['fold']]
    assert abs(fun(sub.target,sub.prediction,zero_division=0)-fold[key])<1e-12
   for r,m in result['per_night'].items():
    sub=frame[frame.record==int(r)]
    assert abs(fun(sub.target,sub.prediction,zero_division=0)-m[key])<1e-12
  if 'score' in frame:
   assert abs(average_precision_score(frame.target,frame.score)-result['pooled']['average_precision'])<1e-12
  checks['metric_checks'].append(path.stem)
  if 'source_sha256' in result:
   current=hashlib.sha256((ROOT/'src/beacon/evaluation.py').read_bytes()).hexdigest()
   if current!=result['source_sha256']:checks['warnings'].append(path.stem+' harness hash differs from current')
# Direct raw comparisons use multiple interior and boundary seconds of every night.
hyp=pd.read_csv(DATA/'hypnograms.csv');freq=rfftfreq(250,1/250);bands=[(.5,4),(4,8),(8,12),(12,16),(16,30),(30,45)]
for r in range(10):
 signal=np.load(DATA/f'signal_{r}.npy',mmap_mode='r');n=signal.shape[1]//250
 points=sorted(set([0,1,29,30,31,1000,n//2,n-1]))
 base=np.load(ROOT/f'baseline/artifacts/features_{r}.npy')
 enr=np.load(ROOT/f'reports/supervised/cache/enriched_v1_{r}_0.npy')
 ctx=np.load(ROOT/f'reports/supervised/cache/enriched_v1_{r}_1.npy')
 wave=np.load(ROOT/f'reports/wavelet_context/cache/components_v1_{r}.npz')
 assert len(base)==len(enr)==len(ctx)==len(wave['stage'])==len(ys[r])
 assert np.array_equal(enr,ctx[:,:126])
 for sec in points:
  window=np.asarray(signal[:,sec*250:(sec+1)*250])
  # Baseline six features by channel in their saved order.
  power=np.abs(np.fft.rfft(window,axis=1)[:,1:41])**2
  total=power.sum(axis=1)
  weighted=np.divide((power*np.arange(1,41)).sum(axis=1),total,out=np.zeros_like(total),where=total>0)
  expected=np.column_stack([window.std(axis=1),window.min(axis=1),window.max(axis=1),np.ptp(window,axis=1),np.arange(1,41)[power.argmax(axis=1)],weighted]).ravel()
  assert np.allclose(base[sec],expected,rtol=2e-5,atol=2e-5)
  # Enriched 120 signal columns computed directly, not calling implementation.
  centered=window-window.mean(axis=1,keepdims=True)
  pow2=np.abs(rfft(centered*np.hanning(250).astype('float32'),axis=1))**2
  tot=pow2[:,(freq>=.5)&(freq<45)].sum(axis=1)+1e-12
  measurements=np.column_stack([np.log1p(window.std(axis=1)),np.log1p(np.sqrt((window**2).mean(axis=1))),np.log1p(np.ptp(window,axis=1)),np.log1p(np.abs(np.diff(window,axis=1)).mean(axis=1))]+[np.log10(pow2[:,(freq>=lo)&(freq<hi)].sum(axis=1)/tot+1e-6) for lo,hi in bands]).ravel()
  assert np.allclose(enr[sec,:120],measurements,rtol=2e-5,atol=2e-5)
  # Naive previous-window mean confirms cached alignment and boundaries.
  prev=enr[max(0,sec-30):sec,:120]
  expectedpast=np.concatenate([np.repeat(enr[:1,:120],max(0,30-sec),axis=0),prev]).mean(axis=0)
  assert np.allclose(ctx[sec,126:246],expectedpast,rtol=1e-4,atol=1e-4)
  assert np.allclose(ctx[sec,246:],enr[sec,:120]-ctx[sec,126:246],rtol=1e-5,atol=1e-5)
  # Wavelet spectrum current block independently reconstructed from raw.
  spectrum=np.log1p(np.abs(np.fft.rfft(centered[:8],axis=1)[:,1:41])**2).mean(axis=0)
  assert np.allclose(wave['spectrum'][sec,:40],spectrum,rtol=2e-5,atol=2e-5)
  current=wave['spectrum'][:,:40]
  previous=np.concatenate([np.repeat(current[:1],max(0,30-sec),axis=0),current[max(0,sec-30):sec]])
  assert np.allclose(wave['spectrum'][sec,40:80],previous.mean(axis=0),rtol=1e-4,atol=1e-4)
  assert np.allclose(wave['spectrum'][sec,80:],current[sec]-wave['spectrum'][sec,40:80],rtol=1e-5,atol=1e-5)
  wt=[haar_energy(centered[c:c+1])[0] for c in range(12)]
  expectedwav=np.concatenate([np.mean(wt[:8],axis=0),np.mean(wt[8:10],axis=0),wt[10],wt[11]])
  assert np.allclose(wave['wavelet'][sec,:24],expectedwav,rtol=2e-5,atol=2e-5)
  current=wave['wavelet'][:,:24]
  previous=np.concatenate([np.repeat(current[:1],max(0,30-sec),axis=0),current[max(0,sec-30):sec]])
  assert np.allclose(wave['wavelet'][sec,24:48],previous.mean(axis=0),rtol=1e-4,atol=1e-4)
  stage=int(hyp[(hyp.record==r)&(hyp.start_s<=sec)].sort_values('start_s').iloc[-1].stage)
  onehot=np.array([stage==v for v in [-1,0,1,2,3,4]],dtype='float32')
  assert np.array_equal(enr[sec,120:],onehot) and np.array_equal(wave['stage'][sec],onehot)
 checks['cache_checks'].append({'record':r,'seconds_checked':points})
(ROOT/'reports/EVALUATION_AUDIT_CHECKS.json').write_text(json.dumps(checks,indent=2)+'\n')
print(json.dumps(checks,indent=2))
