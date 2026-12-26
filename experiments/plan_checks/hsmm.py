"""Audit recheck, approach 27 (duration prior, never run): semi-Markov smoothing of the A45 mix.
Arousal lengths follow the fit nights' histogram; frame evidence is scaled by alpha because neighbouring seconds are not independent."""
import sys; from lib import *
from sklearn.metrics import average_precision_score as AP
from concurrent.futures import ProcessPoolExecutor
M=40
def smooth(l,al,pd,rate):
    """Posterior P(arousal at t). l: calibrated log-odds of the mix. Scaled forward-backward over segments."""
    n=len(l); pri=np.log(.028/.972); e=al*(np.clip(l,-8,8)-pri); C=np.r_[0,np.cumsum(e)]
    # f[t]: evidence of 0..t with t in background just closed; background log-evidence is 0 per second
    lb=np.log1p(-rate); lr=np.log(rate); lpd=np.log(pd)
    F=np.full(n+1,-np.inf); F[0]=0.
    for t in range(1,n+1):
        k=min(M,t-1); a=F[t-1]+lb
        if k>0:   # segment of length d ends at t-1, then one background second t-1..t
            d=np.arange(1,k+1); v=F[t-1-d]+lr+lpd[:k]+C[t-1]-C[t-1-d]; m=v.max(); s=m+np.log(np.exp(v-m).sum()); a=np.logaddexp(a,s+lb)
        F[t]=a
    G=np.full(n+2,-np.inf); G[n]=0.   # G[t]: evidence after a background second ending at t
    for t in range(n-1,-1,-1):
        k=min(M,n-1-t); a=G[t+1]+lb
        if k>0:
            d=np.arange(1,k+1); v=lr+lpd[:k]+C[t+d]-C[t]+lb+G[t+d+1]; m=v.max(); a=np.logaddexp(a,m+np.log(np.exp(v-m).sum()))
        G[t]=a
    Z=F[n]; diff=np.zeros(n+1)
    for t in range(n-1):
        k=min(M,n-1-t); d=np.arange(1,k+1); w=np.exp(np.minimum(F[t]+lr+lpd[:k]+C[t+d]-C[t]+lb+G[t+d+1]-Z,0)); diff[t]+=w.sum(); diff[t+d]-=w
    return np.clip(np.cumsum(diff)[:n],1e-7,1-1e-7)
def test():
    rng=np.random.default_rng(0); n=9; l=rng.normal(-1,2,n); pd=np.full(M,1e-9); pd[:4]=[.1,.4,.3,.2]; import itertools
    e=.7*(l-np.log(.028/.972)); num=np.zeros(n); Z=0
    for x in itertools.product([0,1],repeat=n):
        x=np.array(x)
        if x[-1]: continue
        w=1.
        for a,b in runs(x): w*=.1*pd[b-a-1]
        w*=.9**(n-x.sum())*np.exp((e*x).sum()); Z+=w; num+=w*x
    g=smooth(l,.7,pd,.1); assert abs(g-num/Z).max()<1e-4,(g,num/Z)
def job(a):
    p,i=a; D=load(p); val,cal,z=D['folds'][i]; w=share(D['PLUS'],OSF,.25); fit=[r for r in range(10) if r not in val and r not in cal] if p=='lono' else [r for r in range(10) if r not in val]
    L=np.concatenate([[b-a for a,b in runs(D['Y'][r])] for r in fit]); h=np.bincount(np.minimum(L,M),minlength=M+1)[1:]+.0; h=np.convolve(np.pad(h,2),[.1,.2,.4,.2,.1],'valid')+.05; h/=h.sum(); rate=len(L)/sum(len(D['Y'][r]) for r in fit)
    nights=[*cal,*val] if p=='lono' else val; out={}
    for r in nights:
        m=mix(z,w,r); l=np.log(m/(1-m))
        for al in (.3,.5,.75): out[r,al]=smooth(l,al,h,rate)
        out[r,0]=m
    return i,val,cal,out
if __name__=='__main__':
    test(); p=sys.argv[1]
    with ProcessPoolExecutor(1) as e: R=[job((p,i)) for i in range(10)]
    D=load(p); y=np.concatenate([D['Y'][r] for r in range(10)]); oof={k:v for _,_,_,o in R for k,v in o.items()} if p=='cv10' else None; ref=None
    for al in (0,.3,.5,.75):
        for geo in ((0,) if al==0 else (0,1)):
            pr={};sc={}
            for i,val,cal,o in R:
                o=oof or o; g=lambda r: o[r,al] if not geo else np.sqrt(o[r,al]*o[r,0])
                t=exact(np.concatenate([g(r) for r in cal]))
                # plug-in threshold needs calibrated scores; also refit by empirical calibration F1
                for r in val: sc[r]=np.where(D['st'][r],0,g(r)); pr[r]=(g(r)>=t)&~D['st'][r]
            n=np.array([f1(D,pr,[r]) for r in range(10)]); ref=n if al==0 else ref; s=np.concatenate([sc[r] for r in range(10)]); q=np.argsort(-s); c=np.cumsum(y[q])
            sm=sum(sum(not pr[r][a:b].any() for a,b in runs(D['Y'][r]) if b-a<=5) for r in range(10))
            print(p,'alpha',al,'averaged with the mix' if geo else 'alone','F1 %.4f AP %.4f best-threshold F1 %.4f better %d worst %+.3f short missed %d/190'%(f1(D,pr),AP(y,s),(2*c/(np.arange(1,len(s)+1)+y.sum())).max(),(n-ref>1e-9).sum(),(n-ref).min(),sm),flush=True)
