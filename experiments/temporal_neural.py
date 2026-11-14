"""Small genuinely learned causal Conv1D on second-level physiological features.

Run: .venv/bin/python -u experiments/temporal_neural.py --epochs 12
No validation-night labels influence fitting or threshold selection.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='2'
from pathlib import Path
import argparse,json,time,hashlib,platform,resource,sys
import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from beacon.evaluation import ROOT,CONFIG,load_y,metrics,calibrate

OUT=ROOT/'reports/temporal'
WINDOW=31

def features(record):
    # Existing raw-second (not context) feature cache is shared read-only.
    a=np.load(ROOT/f'reports/supervised/cache/enriched_v1_{record}_0.npy')
    b=a[:,:120].reshape(len(a),12,10)
    groups=np.concatenate([b[:,:8].mean(axis=1),b[:,8:10].mean(axis=1),b[:,10],b[:,11]],axis=1)
    return np.column_stack([groups,a[:,120:]]).astype('float32')

def windows(z):
    padded=np.pad(z,((WINDOW-1,0),(0,0)),mode='edge')
    return np.lib.stride_tricks.sliding_window_view(padded,WINDOW,axis=0)

class TemporalNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Conv1d(46,16,1)
        self.blocks=nn.ModuleList([nn.Conv1d(16,16,3,dilation=d) for d in [1,2,4,8]])
        self.drop=nn.Dropout(.1)
        self.head=nn.Linear(16,1)
    def forward(self,x):
        x=torch.relu(self.input(x))
        for conv in self.blocks:
            # No padding: effective receptive field reaches exactly all31 seconds.
            x=self.drop(torch.relu(conv(x)))
        return self.head(x[:,:,-1]).squeeze(-1)

@torch.no_grad()
def score_record(model,scaler,x,device='cpu'):
    z=np.clip(scaler.transform(x),-8,8).astype('float32')
    view=windows(z);model.eval();scores=[]
    for start in range(0,len(z),2048):
        batch=torch.from_numpy(np.ascontiguousarray(view[start:start+2048])).to(device)
        scores.append(torch.sigmoid(model(batch)).cpu().numpy())
    result=np.concatenate(scores)
    assert len(result)==len(x) and np.isfinite(result).all()
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--epochs',type=int,default=12);ap.add_argument('--device',choices=['cpu','mps'],default='cpu');args=ap.parse_args()
    torch.set_num_threads(2);torch.set_num_interop_threads(2)
    name=f'conv46_causal31_e{args.epochs}';OUT.mkdir(exist_ok=True)
    artifact=ROOT/'artifacts/temporal'/name;artifact.mkdir(parents=True,exist_ok=True)
    params={'architecture':'46->16 pointwise Conv1D+ReLU; four valid Conv1D16->16 kernel3 dilations[1,2,4,8], ReLU/dropout0.1 after each; last output Linear16->1',
      'window_seconds':31,'context':'causal preceding30seconds plus current, left edge replication within each night',
      'features':'40 features: mean enriched10 per EEG8, mean enriched10 per EOG2, EMG10, ECG10; six expert stage one-hot; no engineered temporal means',
      'scaler':'StandardScaler fit only sampled fit center rows; clip transformed values[-8,8]',
      'epochs':args.epochs,'batch_size':512,'optimizer':'AdamW','learning_rate':.001,'weight_decay':.001,
      'loss':'BCEWithLogitsLoss, pos_weight=negative_fit_count/positive_fit_count','threads':2,'device':args.device,
      'early_stopping':False,'gradient_clip_norm':5.,'prediction_smoothing':'none'}
    result={'name':name,'params':params,'protocol':CONFIG,'status':'running','folds':[],'feature_count':46}
    status=OUT/f'{name}.json';status.write_text(json.dumps(result,indent=2))
    x={r:features(r) for r in range(10)};y={r:load_y(r) for r in range(10)}
    frames=[];start=time.time()
    with threadpool_limits(limits=2):
      for fold in CONFIG['folds']:
        tick=time.time();seed=CONFIG['seed']+fold['fold'];rng=np.random.default_rng(seed);torch.manual_seed(seed)
        a=np.concatenate([x[r] for r in fold['fit']]);b=np.concatenate([y[r] for r in fold['fit']]);idx=rng.choice(len(b),min(len(b),CONFIG['max_fit_seconds']),replace=False)
        scaler=StandardScaler().fit(a[idx]);views=[windows(np.clip(scaler.transform(x[r]),-8,8).astype('float32')) for r in fold['fit']]
        # Concatenate only sampled windows, preserving protocol index ordering.
        offsets=np.cumsum([0]+[len(x[r]) for r in fold['fit']]);sample=np.empty((len(idx),46,WINDOW),dtype='float32')
        for i,r in enumerate(fold['fit']):
            m=(idx>=offsets[i])&(idx<offsets[i+1]);sample[m]=views[i][idx[m]-offsets[i]]
        tx=torch.from_numpy(sample);ty=torch.from_numpy(b[idx].astype('float32'))
        model=TemporalNet().to(args.device)
        positive=int(b[idx].sum());posweight=(len(idx)-positive)/positive
        lossfn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(posweight,device=args.device))
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
        epoch_losses=[]
        for epoch in range(args.epochs):
            model.train();order=torch.randperm(len(tx));total=0.
            for batchidx in order.split(512):
                bx=tx[batchidx].to(args.device);by=ty[batchidx].to(args.device)
                opt.zero_grad();loss=lossfn(model(bx),by);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step();total+=float(loss.detach().cpu())*len(batchidx)
            epoch_losses.append(total/len(tx))
            if epoch==0 or (epoch+1)%4==0:print(name,'fold',fold['fold'],'epoch',epoch+1,'loss',epoch_losses[-1],'elapsed',round(time.time()-tick,1),flush=True)
        cal=np.concatenate([score_record(model,scaler,x[r],args.device) for r in fold['calibration']]);cy=np.concatenate([y[r] for r in fold['calibration']]);threshold=calibrate(cy,cal)
        fs=[]
        for r in fold['validation']:
            s=score_record(model,scaler,x[r],args.device);pred=(s>=threshold).astype('int8')
            frame=pd.DataFrame({'record':r,'second':np.arange(len(s)),'fold':fold['fold'],'target':y[r],'score':s,'prediction':pred,'threshold':threshold});frames.append(frame);fs.append(frame)
        ff=pd.concat(fs)
        fr={**fold,'fit_sample_seconds':len(idx),'fit_positive_seconds':positive,'positive_weight':posweight,'threshold':threshold,'calibration_f1':metrics(cy,cal>=threshold)['f1'],
            'epoch_losses':epoch_losses,'parameter_count':sum(p.numel() for p in model.parameters()),'elapsed_seconds':round(time.time()-tick,2),**metrics(ff.target.to_numpy(),ff.prediction.to_numpy(),ff.score.to_numpy())}
        result['folds'].append(fr);status.write_text(json.dumps(result,indent=2));print('FOLD_RESULT',json.dumps(fr),flush=True)
        torch.save({'state_dict':model.cpu().state_dict(),'scaler_mean':scaler.mean_,'scaler_scale':scaler.scale_,'threshold':threshold,'params':params},artifact/f'fold_{fold["fold"]}.pt')
    frame=pd.concat(frames).sort_values(['record','second'])
    assert len(frame)==281520 and not frame.duplicated(['record','second']).any()
    frame.to_csv(OUT/f'{name}_predictions.csv',index=False)
    result.update(status='complete',pooled=metrics(frame.target.to_numpy(),frame.prediction.to_numpy(),frame.score.to_numpy()),
      per_night={str(r):metrics(f.target.to_numpy(),f.prediction.to_numpy(),f.score.to_numpy()) for r,f in frame.groupby('record')},
      elapsed_seconds=round(time.time()-start,2),versions={'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'sklearn':sklearn.__version__},
      resource={'cpu_threads':torch.get_num_threads(),'device':args.device,'mps_available':torch.backends.mps.is_available(),'max_rss_bytes_macos':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
      source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    status.write_text(json.dumps(result,indent=2)+'\n');print('FINAL',json.dumps(result['pooled']),flush=True)

if __name__=='__main__':main()
