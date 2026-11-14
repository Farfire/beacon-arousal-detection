"""Reproducible normal-only autoencoder and DBSCAN anomaly experiments."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='2'
from pathlib import Path
import json,time,traceback,platform,warnings,hashlib
import numpy as np
import pandas as pd
import scipy,sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import f1_score,precision_score,recall_score,average_precision_score
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data'
OUT=ROOT/'reports/anomaly'
CONFIG=json.loads((ROOT/'configs/cv.json').read_text())
OUT.mkdir(parents=True,exist_ok=True)


def metrics(y,p,s):
    return {'f1':float(f1_score(y,p,zero_division=0)), 'precision':float(precision_score(y,p,zero_division=0)),
            'recall':float(recall_score(y,p,zero_division=0)), 'average_precision':float(average_precision_score(y,s)),
            'seconds':len(y),'positive_seconds':int(y.sum()),'predicted_positive_seconds':int(p.sum())}


def load(r,feature_set='baseline'):
    x=np.load(ROOT/f'baseline/artifacts/features_{r}.npy')
    y=np.load(DATA/f'target_{r}.npy')
    if feature_set=='context_changes':
        v=x.reshape(len(x),12,6)
        now=np.concatenate([np.log1p(v[:,:,0]),np.log1p(v[:,:,3]),v[:,:,4],v[:,:,5]],axis=1)
        padded=np.concatenate([np.repeat(now[:1],30,axis=0),now])
        cs=np.vstack([np.zeros((1,now.shape[1])),np.cumsum(padded,axis=0,dtype=np.float64)])
        past=(cs[30:-1]-cs[:-31])/30
        x=(now-past).astype(np.float32)
    return x,y


class Detector:
    def __init__(self,params,seed):self.params=params;self.seed=seed
    def fit(self,x):
        p=self.params
        self.scaler=StandardScaler().fit(x)
        z=np.clip(self.scaler.transform(x),-8,8)
        if p['kind']=='autoencoder':
            self.net=MLPRegressor(hidden_layer_sizes=tuple(p['hidden_layer_sizes']),activation='relu',solver='adam',
                alpha=p['alpha'],batch_size=p['batch_size'],learning_rate_init=p['learning_rate_init'],
                max_iter=p['max_iter'],shuffle=True,random_state=self.seed,tol=1e-4,
                n_iter_no_change=8,early_stopping=False)
            self.net.fit(z,z)
            self.details={'iterations':int(self.net.n_iter_),'final_loss':float(self.net.loss_),'estimator_parameters':self.net.get_params()}
        else:
            self.pca=PCA(n_components=p['pca_components'],whiten=True,random_state=self.seed).fit(z)
            z=self.pca.transform(z)
            k=p['min_samples']
            nbr=NearestNeighbors(n_neighbors=k,n_jobs=2).fit(z)
            kd=nbr.kneighbors(z)[0][:,-1]
            self.eps=float(np.quantile(kd,p['eps_k_distance_quantile']))
            db=DBSCAN(eps=self.eps,min_samples=k,n_jobs=2).fit(z)
            core=z[db.core_sample_indices_]
            if len(core)==0:raise RuntimeError('No DBSCAN core points')
            self.nn=NearestNeighbors(n_neighbors=1,n_jobs=2).fit(core)
            self.details={'eps':self.eps,'core_points':len(core),'fit_noise_fraction':float(np.mean(db.labels_==-1)),
                          'clusters':len(set(db.labels_)-{-1}),'pca_explained_variance':float(self.pca.explained_variance_ratio_.sum())}
        return self
    def score(self,x):
        z=np.clip(self.scaler.transform(x),-8,8)
        if self.params['kind']=='autoencoder':
            # Chunking limits memory; each sample is independent.
            return np.concatenate([np.mean((a-self.net.predict(a))**2,axis=1) for a in np.array_split(z,max(1,len(z)//8192))])
        return self.nn.kneighbors(self.pca.transform(z))[0][:,0]/self.eps


def run(name,params):
    start=time.monotonic()
    dest=OUT/name;dest.mkdir(exist_ok=True)
    all_y=[];all_p=[];all_s=[];folds=[];nights=[]
    warnings_list=[]
    feature_set=params.get('feature_set','baseline')
    def features(r):return load(r,feature_set)
    for fold in CONFIG['folds']:
        tick=time.monotonic();seed=CONFIG['seed']+fold['fold']
        x=np.concatenate([features(r)[0] for r in fold['fit']])
        y=np.concatenate([features(r)[1] for r in fold['fit']])
        # Match parent uniform fit sample cap, then retain only known normal seconds.
        rng=np.random.default_rng(seed)
        idx=rng.choice(len(y),min(CONFIG['max_fit_seconds'],len(y)),replace=False)
        idx=idx[y[idx]==0]
        if len(idx)>params['max_normal_fit_seconds']:idx=rng.choice(idx,params['max_normal_fit_seconds'],replace=False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            det=Detector(params,seed).fit(x[idx])
        warnings_list.extend([str(w.message) for w in caught])
        xc=np.concatenate([features(r)[0] for r in fold['calibration']]);yc=np.concatenate([features(r)[1] for r in fold['calibration']])
        sc=det.score(xc)
        # Fixed, predeclared search grid: high anomaly score means arousal.
        quantiles=np.linspace(0,1,201)
        thresholds=np.unique(np.quantile(sc,quantiles))
        fs=np.array([f1_score(yc,sc>=t,zero_division=0) for t in thresholds])
        threshold=float(thresholds[np.argmax(fs)])
        fy=[];fp=[];fscores=[]
        for r in fold['validation']:
            xv,yv=features(r);sv=det.score(xv);pv=(sv>=threshold).astype('int8')
            np.savez_compressed(dest/f'predictions_night_{r}.npz',record=r,second=np.arange(len(yv)),target=yv,score=sv,prediction=pv,fold=fold['fold'])
            nights.append({'record':r,'fold':fold['fold'],**metrics(yv,pv,sv)})
            fy.append(yv);fp.append(pv);fscores.append(sv)
        fy=np.concatenate(fy);fp=np.concatenate(fp);fscores=np.concatenate(fscores)
        result={**fold,'fit_normal_rows':len(idx),'threshold':threshold,'calibration_f1':float(fs.max()),
                'fit_details':det.details,'elapsed_seconds':round(time.monotonic()-tick,2),**metrics(fy,fp,fscores)}
        folds.append(result);all_y.append(fy);all_p.append(fp);all_s.append(fscores)
        print(name,'fold',fold['fold'],json.dumps(result),flush=True)
        (dest/'partial.json').write_text(json.dumps(folds,indent=2))
    # Scores from different fitted detectors are not calibrated across folds;
    # pooled AP is descriptive only. Pooled F1 uses fold-specific calibrated cutoffs.
    result={'name':name,'family':'semi-supervised anomaly detection','params':params,'cv_config':CONFIG,
            'feature_settings':{'source':feature_set, 'context_definition':'if context_changes: 48 current-minus-preceding30s features; log1p(std), log1p(range), peak_frequency, mean_frequency for12 channels; pad beginning with first second','scaler':'StandardScaler fit on normal training sample','clip_scaled':[-8,8]},
            'score_definition':'mean squared feature reconstruction error' if params['kind']=='autoencoder' else 'distance to nearest fitted DBSCAN core point divided by fit-only eps',
            'calibration':{'grid':'201 quantiles linspace(0,1,201) of calibration scores','prediction':'score >= threshold','selection':'maximum calibration F1'},
            'pooled':metrics(np.concatenate(all_y),np.concatenate(all_p),np.concatenate(all_s)),
            'folds':folds,'per_night':nights,'elapsed_seconds':round(time.monotonic()-start,2),
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'protocol_sha256':hashlib.sha256((ROOT/'configs/cv.json').read_bytes()).hexdigest(),
            'versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__},
            'warnings':sorted(set(warnings_list)),
            'limitations':['Normal class labels are used for fit selection, so this is semi-supervised, not fully unsupervised.',
                            'Fit sample cap differs by detector; compare as bounded exploratory experiments.',
                            'Anomalies include artifacts and sleep stage transitions, not only arousals.',
                            'Pooled average precision mixes raw fold-specific score scales; use fold AP for interpretation.',
                            'Baseline feature variants have no temporal context; context_changes uses only earlier seconds within each separate night.']}
    (dest/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    variants=[
      ('autoencoder_8',{'kind':'autoencoder','hidden_layer_sizes':[32,8,32],'alpha':0.001,'batch_size':256,'learning_rate_init':0.001,'max_iter':35,'max_normal_fit_seconds':20000}),
      ('autoencoder_3',{'kind':'autoencoder','hidden_layer_sizes':[24,3,24],'alpha':0.01,'batch_size':256,'learning_rate_init':0.001,'max_iter':35,'max_normal_fit_seconds':20000}),
      ('dbscan_pca8',{'kind':'dbscan','pca_components':8,'min_samples':15,'eps_k_distance_quantile':0.9,'max_normal_fit_seconds':6000}),
      ('autoencoder_context8',{'kind':'autoencoder','feature_set':'context_changes','hidden_layer_sizes':[32,8,32],'alpha':0.001,'batch_size':256,'learning_rate_init':0.001,'max_iter':35,'max_normal_fit_seconds':20000})]
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--only',choices=[name for name,_ in variants])
    args=parser.parse_args()
    results=[]
    with threadpool_limits(limits=2):
        for name,params in variants:
            if args.only and args.only!=name:continue
            try:results.append(run(name,params))
            except Exception:
                failure={'name':name,'params':params,'traceback':traceback.format_exc()}
                (OUT/f'{name}_failure.json').write_text(json.dumps(failure,indent=2));print(failure,flush=True)
    results=[json.loads(path.read_text()) for path in sorted(OUT.glob('*/result.json'))]
    (OUT/'summary.json').write_text(json.dumps([{'name':r['name'],'pooled':r['pooled'],'elapsed_seconds':r['elapsed_seconds']} for r in results],indent=2)+'\n')

if __name__=='__main__':main()
