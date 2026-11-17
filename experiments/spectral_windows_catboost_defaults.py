"""Recover CatBoost resolved defaults with identical audit refits and score checks."""
from spectral_windows import *


def main():
    control=json.loads((OUT/'catboost_control.json').read_text());resolved=[]
    x={r:feature_fn('combined')(r) for r in range(10)};y={r:load_y(r) for r in range(10)}
    for fold in CONFIG['folds']:
        started=time.time();seed=CONFIG['seed']+fold['fold']
        X=np.concatenate([x[r] for r in fold['fit']]);Y=np.concatenate([y[r] for r in fold['fit']])
        idx=np.random.default_rng(seed).choice(len(Y),60000,replace=False)
        settings=control['params']['estimator_settings'][fold['fold']]
        assert hashlib.sha256(idx.tobytes()).hexdigest()==settings['sample_index_sha256']
        model=SmoothedCatBoost(seed,CONFIGS['depth6'])
        assert model.model.get_params()==settings['params']
        with warnings.catch_warnings(record=True) as caught,threadpool_limits(limits=2):
            warnings.simplefilter('always');model.fit(X[idx],Y[idx])
            for r in fold['calibration']+fold['validation']:
                with np.load(CACHE/f'catboost_control_fold{fold["fold"]}_night{r}.npz') as z:
                    assert np.array_equal(model.predict_proba(x[r])[:,1],z['score'])
        assert not caught
        resolved.append(dict(fold=fold['fold'],seed=seed,all_resolved_params=model.model.get_all_params(),fit_sample_index_sha256=settings['sample_index_sha256'],elapsed_seconds=time.time()-started,exact_score_match=True))
        print('CatBoost resolved-default audit',fold['fold'],'passed',flush=True)
        del X,Y,model
    result=dict(status='passed',note='Three identical control audit refits solely recover CatBoost get_all_params after fitting. Exact calibration/validation probabilities match original saved control. No parameter, budget or cutoff change. These are additional audit refits, not new candidate results.',folds=resolved,catboost_version=catboost.__version__,control_result_sha256=digest(OUT/'catboost_control.json'),script_sha256=digest(Path(__file__)))
    (OUT/'catboost_resolved_defaults.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
