"""Recompute V2 coverage, labels, every metric, fixed splits and fit budgets."""
from pathlib import Path
import sys,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
from beacon.evaluation import ROOT,CONFIG,load_y,metrics
OUT=ROOT/'reports/full_fit'
def main():
    results={}
    for path in sorted(OUT.glob('v2_*.json')):
        saved=json.loads(path.read_text())
        if saved['status']!='complete':continue
        name=saved['name'];frame=pd.read_csv(OUT/f'{name}_predictions.csv')
        assert len(frame)==281520 and not frame.duplicated(['record','second']).any()
        assert set(frame.record)==set(range(10))
        trained=saved['params']['budget']!='untrained_reference'
        if trained:
            assert np.isfinite(frame[['score','threshold']]).all().all()
            assert ((frame.score>=frame.threshold).astype(int)==frame.prediction).all()
        def check(f,previous):
            m=metrics(f.target.to_numpy(),f.prediction.to_numpy(),f.score.to_numpy() if trained else None)
            for k,v in m.items():assert np.isclose(previous[k],v,rtol=0,atol=1e-12)
            return m
        pooled=check(frame,saved['pooled'])
        for fold in CONFIG['folds']:
            f=frame[frame.fold==fold['fold']]
            assert set(f.record)==set(fold['validation'])
            assert set(fold['fit']).isdisjoint(fold['calibration']+fold['validation'])
            check(f,saved['folds'][fold['fold']])
            if trained:
                expected=60000 if saved['params']['budget']=='control60k' else sum(len(load_y(r)) for r in fold['fit'])
                assert saved['folds'][fold['fold']]['fit_sample_seconds']==expected
        for r,f in frame.groupby('record'):
            f=f.sort_values('second')
            assert np.array_equal(f.second.to_numpy(),np.arange(len(load_y(r))))
            assert np.array_equal(f.target.to_numpy(),load_y(r))
            check(f,saved['per_night'][str(r)])
        results[name]={'status':'passed','rows':len(frame),'pooled':pooled,'predictions_sha256':hashlib.sha256((OUT/f'{name}_predictions.csv').read_bytes()).hexdigest()}
    (OUT/'audit.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))
if __name__=='__main__':main()
