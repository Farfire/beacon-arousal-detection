"""Deterministic untrained references, without threshold optimisation."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
from beacon.evaluation import ROOT,CONFIG,load_y,metrics
out=ROOT/'reports/references';out.mkdir(parents=True,exist_ok=True)
for name in ['all_negative','all_positive','random_prevalence']:
 frames=[];folds=[]
 for fold in CONFIG['folds']:
  p=np.concatenate([load_y(r) for r in fold['fit']]).mean();rng=np.random.default_rng(CONFIG['seed']+fold['fold']);fs=[]
  for r in fold['validation']:
   y=load_y(r);pred=np.zeros(len(y),dtype=np.int8) if name=='all_negative' else np.ones(len(y),dtype=np.int8) if name=='all_positive' else (rng.random(len(y))<p).astype(np.int8)
   f=pd.DataFrame({'record':r,'second':np.arange(len(y)),'fold':fold['fold'],'target':y,'prediction':pred});frames.append(f);fs.append(f)
  f=pd.concat(fs);folds.append({**fold,'fit_prevalence':float(p),**metrics(f.target.to_numpy(),f.prediction.to_numpy())})
 f=pd.concat(frames).sort_values(['record','second']);f.to_csv(out/f'{name}_predictions.csv',index=False)
 (out/f'{name}.json').write_text(json.dumps({'name':name,'status':'complete','params':{'seed':42,'threshold':'none','description':name},'protocol':CONFIG,'folds':folds,'pooled':metrics(f.target.to_numpy(),f.prediction.to_numpy()),'per_night':{str(r):metrics(g.target.to_numpy(),g.prediction.to_numpy()) for r,g in f.groupby('record')}},indent=2)+'\n')
 print(name,metrics(f.target.to_numpy(),f.prediction.to_numpy()))
