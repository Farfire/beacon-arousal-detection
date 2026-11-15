"""Posthoc diagnostic: single-night objective on the pooled201 grid."""
from calibration_v3 import OUT,metrics,np,pd,json,Path,hashlib,time

def main():
    for model in ('rf72','contextual_hgb','multiscale_hgb','catboost_depth6','equalweight_ensemble'):
        started=time.time();base=json.loads((OUT/f'v3_{model}_pooled_two.json').read_text());frame=pd.read_csv(OUT/f'v3_{model}_pooled_two_predictions.csv');folds=[]
        for fold in base['folds']:
            rel=fold['calibration_reliability'];r=fold['calibration'][0];grid=np.array(rel['grid']);curve=np.array(rel['night_f1_curves'][str(r)]);t=float(grid[np.argmax(curve)])
            selected=np.flatnonzero(grid==fold['threshold']);assert len(selected)==1 and curve.max()>=curve[selected[0]]
            rows=frame.fold==fold['fold'];frame.loc[rows,'threshold']=t;frame.loc[rows,'prediction']=(frame.loc[rows,'score']>=t).astype(np.int8);ff=frame.loc[rows]
            calibration_metrics={}
            for q in fold['calibration']:
                with np.load(OUT/f'cache/{model}_fold{fold["fold"]}_night{q}.npz') as p:
                    assert set(np.unique(p['target']))<={0,1};calibration_metrics[str(q)]=metrics(p['target'],(p['score']>=t).astype(np.int8),p['score'])
            assert np.isclose(calibration_metrics[str(r)]['f1'],curve.max())
            result={**fold,'threshold':t,'calibration_metrics':calibration_metrics,**metrics(ff.target.to_numpy(),ff.prediction.to_numpy(),ff.score.to_numpy())};folds.append(result)
        base.update(name=f'v3_{model}_single_common_grid',folds=folds,pooled=metrics(frame.target.to_numpy(),frame.prediction.to_numpy(),frame.score.to_numpy()),per_night={str(r):metrics(f.target.to_numpy(),f.prediction.to_numpy(),f.score.to_numpy()) for r,f in frame.groupby('record')},diagnostic='Posthoc after HGB results: single-night F1 objective on same pooled201 grid as two-night objective. Threshold chosen on calibration only; no new training or candidate promotion.',diagnostic_elapsed_seconds=time.time()-started)
        base['params']['method']='single_common_grid';base['source_hashes']['experiments/calibration_v3_grid_check.py']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        frame.to_csv(OUT/f'{base["name"]}_predictions.csv',index=False);(OUT/f'{base["name"]}.json').write_text(json.dumps(base,indent=2)+'\n');print(base['name'],base['pooled'])

if __name__=='__main__':main()
