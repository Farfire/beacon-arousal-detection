"""Diagnosis only: how sensitive is the A45 mix to share, member choice and light decoding? LONO, CV10 and V1, exact thresholds."""
import sys; from lib import *
from sklearn.metrics import average_precision_score as AP
from concurrent.futures import ProcessPoolExecutor
def go(p):
    D=load(p); P=D['PLUS']; y=np.concatenate([D['Y'][r] for r in range(10)]); FT=['osf_ft_tcn','osf_ft_fuse']; out=[]
    V={'A43':P,'A45 .25':share(P,OSF,.25),'A45 .5':share(P,OSF,.5),'ft .25':share(P,FT,.25),'ft .4':share(P,FT,.4),'ft .5':share(P,FT,.5),'ft .6':share(P,FT,.6),'ft .75':share(P,FT,.75),'ft 1':share(P,FT,1.)}
    ref=None
    def rep(k,w,**kw):
        nonlocal ref
        pr,sc,T=score(D,w,**kw); n=[f1(D,pr,[r]) for r in range(10)]; ref=n if k=='A45 .25' else ref
        d=np.subtract(n,ref) if ref else np.zeros(10); out.append(f"{p:5s}{k:14s} F1 {f1(D,pr):.4f} AP {AP(y,np.concatenate([sc[r] for r in range(10)])):.4f} better {int((d>1e-9).sum())} worst {d.min():+.3f}")
    for k,w in V.items(): rep(k,w)
    sm=lambda k:(lambda v:np.convolve(np.pad(v,len(k)//2,mode='edge'),k,'valid'))
    rep('A45 smooth3',V['A45 .25'],post=sm(np.array([.25,.5,.25])))
    grid=lambda s: np.quantile(s,1-.0275)
    return '\n'.join(out)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as e:
        for r in e.map(go,['lono','cv10','v1']): print(r)
