"""Rerun untrained references under V3 without overwriting V1 results."""
from calibration_v3 import OUT,CONFIG,load_y,metrics,np,pd,json,hashlib,Path,time

def main():
    started=time.time();provenance=json.loads((OUT/'status.json').read_text())
    provenance.pop('status');provenance['source_hashes'][str(Path(__file__).relative_to(Path(__file__).resolve().parents[1]))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for name in ('all_negative','all_positive','random_prevalence'):
        frames=[];folds=[]
        for fold in CONFIG['folds']:
            prevalence=np.concatenate([load_y(r) for r in fold['fit']]).mean();rng=np.random.default_rng(CONFIG['seed']+fold['fold']);parts=[]
            for r in fold['validation']:
                y=load_y(r);pred=np.zeros(len(y),dtype=np.int8) if name=='all_negative' else np.ones(len(y),dtype=np.int8) if name=='all_positive' else (rng.random(len(y))<prevalence).astype(np.int8)
                frame=pd.DataFrame(dict(record=r,second=np.arange(len(y)),fold=fold['fold'],target=y,prediction=pred));frames.append(frame);parts.append(frame)
            ff=pd.concat(parts);folds.append(dict(**fold,fit_prevalence=float(prevalence),**metrics(ff.target.to_numpy(),ff.prediction.to_numpy())))
        frame=pd.concat(frames).sort_values(['record','second']);assert len(frame)==281520 and not frame.duplicated(['record','second']).any()
        run_name='v3_'+name;frame.to_csv(OUT/f'{run_name}_predictions.csv',index=False)
        result=dict(name=run_name,status='complete',**provenance,params=dict(protocol_version='cv_calibration_v3',seed=CONFIG['seed'],threshold='none',description=name),folds=folds,pooled=metrics(frame.target.to_numpy(),frame.prediction.to_numpy()),per_night={str(r):metrics(g.target.to_numpy(),g.prediction.to_numpy()) for r,g in frame.groupby('record')},elapsed_seconds=time.time()-started,warnings=[])
        (OUT/f'{run_name}.json').write_text(json.dumps(result,indent=2)+'\n');print(run_name,result['pooled'])

if __name__=='__main__':main()
