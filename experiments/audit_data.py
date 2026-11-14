"""Audit array headers, every label and submission ID against competition tables."""
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
from beacon.evaluation import ROOT,DATA

def main():
 records=pd.read_csv(DATA/'recordings.csv');channels=pd.read_csv(DATA/'channels.csv');targets=pd.read_csv(DATA/'targets_train.csv');hyp=pd.read_csv(DATA/'hypnograms.csv');sample=pd.read_csv(DATA/'sample.csv')
 assert records.record.tolist()==list(range(15));assert channels['index'].tolist()==list(range(12))
 assert channels.groupby('type').size().to_dict()=={'ecg':1,'eeg':8,'emg':1,'eog':2}
 assert len(sample)==145260 and sample.identifier.is_unique
 report={'status':'passed','recordings':[],'expected_channels':channels.to_dict('records'),'walkthrough':'arousals-walkthrough-notebook.ipynb','notebook_sha256':hashlib.sha256((DATA/'arousals-walkthrough-notebook.ipynb').read_bytes()).hexdigest()}
 testids=[];stage_totals={}
 for row in records.itertuples():
  a=np.load(DATA/f'signal_{row.record}.npy',mmap_mode='r')
  assert a.shape==(12,row.n_samples) and a.dtype==np.float32 and row.sample_rate==250 and row.n_samples==row.duration_s*250
  for start in range(0,a.shape[1],250000):assert np.isfinite(a[:,start:start+250000]).all()
  n=int(row.duration_s);h=hyp[hyp.record==row.record].sort_values('start_s');assert len(h)>0 and h.start_s.iloc[0]==0
  stages=h.stage.to_numpy()[np.searchsorted(h.start_s,np.arange(n),side='right')-1]
  result={'record':int(row.record),'split':row.split,'shape':list(a.shape),'seconds':n,'dtype':str(a.dtype),'finite':True}
  if row.split=='train':
   y=np.load(DATA/f'target_{row.record}.npy');t=targets[targets.record==row.record].sort_values('second')
   assert len(y)==n and set(np.unique(y))<={0,1};assert np.array_equal(t.second,np.arange(n)) and np.array_equal(t.target,y)
   assert np.array_equal(t.identifier,row.record*100000+np.arange(n))
   result['arousal_seconds']=int(y.sum())
   for stage in [-1,0,1,2,3,4]:
    st=stage_totals.setdefault(str(stage),{'seconds':0,'arousal_seconds':0});st['seconds']+=int((stages==stage).sum());st['arousal_seconds']+=int(y[stages==stage].sum())
  else:testids.extend((row.record*100000+np.arange(n)).tolist())
  report['recordings'].append(result)
 assert np.array_equal(sample.identifier,np.array(testids));assert len(targets)==281520 and targets.identifier.is_unique
 report.update(labelled_seconds=len(targets),test_seconds=len(sample),stage_label_overlap=stage_totals,notes=['Loaded every provided signal channel and night; all samples finite.','Targets match NPY and CSV representations exactly.','Sleep stages are30-second annotations; wake-associated arousal seconds must be measured before hard masking.','Notebook loader shape(channels,samples),250Hz,1target/sec and record*100000+second match implementation.'])
 (ROOT/'reports/DATA_AUDIT.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'status':'passed','labelled_seconds':len(targets),'test_seconds':len(sample),'stage_label_overlap':stage_totals},indent=2))
if __name__=='__main__':main()
