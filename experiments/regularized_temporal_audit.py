"""Independent recomputation of regularized temporal predictions and calibration cutoffs."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k] = '2'
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score

ROOT=Path(__file__).resolve().parents[1]
MAIN_ROOT=ROOT.parent.parent if ROOT.parent.name=='.worktrees' else ROOT
DATA=MAIN_ROOT/'beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data'
OUT=ROOT/'reports'/'regularized_temporal'
CONFIG=json.loads((ROOT/'configs/cv.json').read_text())

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def metrics(y,p,s):
 return {'f1':float(f1_score(y,p,zero_division=0)),'precision':float(precision_score(y,p,zero_division=0)), 'recall':float(recall_score(y,p,zero_division=0)), 'average_precision':float(average_precision_score(y,s)), 'seconds':int(len(y)), 'positive_seconds':int(y.sum()),'predicted_positive_seconds':int(p.sum())}

report={'protocol_sha256':sha(ROOT/'configs/cv.json'),'validated_seconds_expected':281520,'candidates':{},'leakage_checks':{'whole_night_disjoint':True,'all_validation_nights_once':True}}
all_rows=[]
for fold in CONFIG['folds']:
 assert set(fold['fit']).isdisjoint(fold['calibration']) and set(fold['fit']).isdisjoint(fold['validation']) and set(fold['calibration']).isdisjoint(fold['validation'])
assert sorted(r for f in CONFIG['folds'] for r in f['validation'])==list(range(10))
for name in ['control_hgb_multiscale_smooth5','control_catboost_depth6','control_ensemble_hgb_catboost','bitcn_regularized_raw','bitcn_regularized_temp','blend_champ_regularized_temp']:
 result=json.loads((OUT/f'{name}.json').read_text())
 pred_path=OUT/f'{name}_predictions.csv'
 df=pd.read_csv(pred_path)
 assert len(df)==281520 and not df.duplicated(['record','second']).any()
 assert np.isfinite(df.score).all() and set(df.prediction.unique()) <= {0,1}
 for f in CONFIG['folds']:
  rows=df[df.fold==f['fold']]
  assert set(rows.record.unique())==set(f['validation'])
  for r in f['validation']:
   assert np.array_equal(rows[rows.record==r].second.to_numpy(),np.arange(len(np.load(DATA/f'target_{r}.npy'))))
  scores=np.load(OUT/'cache'/f'{name}_scores.npz')
  ca=np.concatenate([scores[f"f{f['fold']}_r{r}"] for r in f['calibration']])
  cy=np.concatenate([np.load(DATA/f'target_{r}.npy') for r in f['calibration']])
  grid=np.unique(np.quantile(ca,np.linspace(0,1,201)))
  f1s=[f1_score(cy,ca>=t,zero_division=0) for t in grid]
  threshold=float(grid[int(np.argmax(f1s))])
  stored=result['folds'][f['fold']]
  assert abs(threshold-stored['threshold'])<1e-12, (name,f['fold'],threshold,stored['threshold'])
  assert all(len(scores[f"f{f['fold']}_r{r}"])==len(np.load(DATA/f'target_{r}.npy')) for r in f['calibration']+f['validation'])
  if name.startswith('bitcn_regularized'):
   offsets=np.cumsum([0]+[len(np.load(DATA/f'target_{r}.npy')) for r in f['fit']])
   sample=np.random.default_rng(CONFIG['seed']+f['fold']).choice(int(offsets[-1]),size=CONFIG['max_fit_seconds'],replace=False)
   sample_hash=hashlib.sha256(np.ascontiguousarray(sample,dtype=np.int64).tobytes()).hexdigest()
   assert len(sample)==60000 and sample_hash==stored['fit_sample_idx_sha256']
   assert stored['fit_sample_seconds']==60000
  if name=='bitcn_regularized_temp':
   assert 'temperature' in stored
  valid=rows
  assert np.allclose(valid.threshold.to_numpy(),threshold,rtol=0,atol=1e-12)
  for r in f['validation']:
   d=valid[valid.record==r]
   truth=np.load(DATA/f'target_{r}.npy')
   assert np.array_equal(d.target.to_numpy(),truth)
  y=valid.target.to_numpy(); p=valid.prediction.to_numpy(); s=valid.score.to_numpy()
  independent=metrics(y,p,s); stored=result['folds'][f['fold']]
  for k in ('f1','precision','recall','average_precision'):
   assert abs(independent[k]-stored[k])<1e-11,(name,f['fold'],k,independent[k],stored[k])
  all_rows.append(valid)
 pooled=pd.concat([x for x in all_rows if x is not None]) if False else df
 po=metrics(df.target.to_numpy(),df.prediction.to_numpy(),df.score.to_numpy())
 for k in ('f1','precision','recall','average_precision'):
  assert abs(po[k]-result['pooled'][k])<1e-11,(name,k,po[k],result['pooled'][k])
 report['candidates'][name]={'prediction_sha256':sha(pred_path),'rows':len(df),'pooled':po,'fold_f1':[round(x['f1'],9) for x in result['folds']],'calibration_thresholds':[x['threshold'] for x in result['folds']],'source_sha256':result['source_sha256'],'warnings':result['warnings']}
 report['validated_seconds_expected']=min(report['validated_seconds_expected'],len(df))
assert report['validated_seconds_expected']==281520
report['all_candidates_pass']=True
(OUT/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
