"""Recompute metrics and frozen split/label/coverage checks from local predictions."""
from pathlib import Path
import sys,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
from beacon.evaluation import ROOT,CONFIG,load_y,metrics
OUT=ROOT/'reports/wavelet_multiscale'
def main():
    results={}
    for path in sorted(OUT.glob('hgb_*_smooth5.json')):
        saved=json.loads(path.read_text())
        if saved['status']!='complete':continue
        name=saved['name'];frame=pd.read_csv(OUT/f'{name}_predictions.csv')
        assert len(frame)==281520 and not frame.duplicated(['record','second']).any()
        assert set(frame.record)==set(range(10))
        assert np.isfinite(frame[['score','threshold']]).all().all()
        assert ((frame.score>=frame.threshold).astype(int)==frame.prediction).all()
        pooled=metrics(frame.target.to_numpy(),frame.prediction.to_numpy(),frame.score.to_numpy())
        for key,value in pooled.items():assert np.isclose(saved['pooled'][key],value,rtol=0,atol=1e-12)
        for fold in CONFIG['folds']:
            f=frame[frame.fold==fold['fold']]
            assert set(f.record)==set(fold['validation'])
            assert set(fold['fit']).isdisjoint(fold['calibration']+fold['validation'])
            m=metrics(f.target.to_numpy(),f.prediction.to_numpy(),f.score.to_numpy())
            for key,value in m.items():assert np.isclose(saved['folds'][fold['fold']][key],value,atol=1e-12,rtol=0)
            assert saved['folds'][fold['fold']]['fit_sample_seconds']==60000
        for r,f in frame.groupby('record'):
            f=f.sort_values('second')
            assert np.array_equal(f.second.to_numpy(),np.arange(len(load_y(r))))
            assert np.array_equal(f.target.to_numpy(),load_y(r))
            m=metrics(f.target.to_numpy(),f.prediction.to_numpy(),f.score.to_numpy())
            for key,value in m.items():assert np.isclose(saved['per_night'][str(r)][key],value,atol=1e-12,rtol=0)
        results[name]={'status':'passed','rows':len(frame),'pooled':pooled,'predictions_sha256':hashlib.sha256((OUT/f'{name}_predictions.csv').read_bytes()).hexdigest()}
    (OUT/'audit.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))
if __name__=='__main__':main()
