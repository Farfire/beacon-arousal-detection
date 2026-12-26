"""Audit recheck, approaches 05/06/10: do the old trees help today's mix at a small share? Platt calibration on calibration nights."""
import sys; from lib import *
from sklearn.metrics import average_precision_score as AP
from sklearn.linear_model import LogisticRegression as LR
B='../../../../Coding/Beacon Arousal Detection/.git/worktree-archive/experiment--2026-12-11-fullnight-neural/reports/fullnight_neural/cache/'
lg=lambda p:np.log(np.clip(p,1e-5,1-1e-5)/(1-np.clip(p,1e-5,1-1e-5)))
for p,d in (('lono','trees'),('lono','trees_allfit'),('v1','trees')):
    D=load(p); y=np.concatenate([D['Y'][r] for r in range(10)]); P=share(D['PLUS'],OSF,.25)
    for i,(val,cal,z) in enumerate(D['folds']):
        import json; j=json.load(open(f'{B}{d}/trees_{p}_fold{i}.json')); assert j['fold']['validation']==list(val) and j['fold']['calibration']==list(cal)
        t=np.load(f'{B}{d}/trees_{p}_fold{i}.npz'); cy=np.concatenate([D['Y'][r] for r in cal])
        for m in ('hgb','catboost'):
            if f'{m}_{val[0]}' not in t.files: continue
            c=LR(C=1e3).fit(lg(np.concatenate([t[f'{m}_{r}'] for r in cal]))[:,None],cy); z[m]={r:lg(t[f'{m}_{r}'])*c.coef_[0,0]+c.intercept_[0] for r in [*cal,*val]}
    ref=None
    T=[m for m in ('hgb','catboost') if m in D['folds'][0][2]]
    for q in (0,.05,.1,.2,.3,1):
        pr,sc,_=score(D,share(P,T,q)); n=np.array([f1(D,pr,[r]) for r in range(10)]); ref=n if q==0 else ref
        print(p,d,T,'share',q,'F1 %.4f AP %.4f better %d worst %+.3f'%(f1(D,pr),AP(y,np.concatenate([sc[r] for r in range(10)])),(n-ref>1e-9).sum(),(n-ref).min()))
