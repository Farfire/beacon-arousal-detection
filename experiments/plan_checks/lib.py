import pickle, numpy as np, os
OSF=['osf_frozen_tcn','osf_frozen_fuse','osf_ft_tcn','osf_ft_fuse']
sig=lambda v:1/(1+np.exp(-np.asarray(v,np.float64)))
def load(p): return pickle.load(open(f'artifacts/plan_checks/{p}.pkl','rb'))
def exact(s):
    s=np.sort(s)[::-1]; return s[np.argmax(2*np.cumsum(s)/(np.arange(1,len(s)+1)+s.sum()))]
def share(P,ms,q): return {**{m:w*(1-q) for m,w in P.items()},**{m:q/len(ms) for m in ms}}
def mix(z,w,r): return sig(sum(c*z[m][r] for m,c in w.items()))
def runs(x):
    d=np.diff(np.r_[0,np.asarray(x,int),0]); return list(zip(np.where(d==1)[0],np.where(d==-1)[0]))
def score(D,w,post=None,thr=exact):
    pr={};sc={};T={}
    for val,cal,z in D['folds']:
        s={r:mix(z,w,r) for r in [*cal,*val]}
        if post: s={r:post(v) for r,v in s.items()}
        t=thr(np.concatenate([s[r] for r in cal]))
        for r in val: pr[r]=(s[r]>=t)&~D['st'][r]; sc[r]=np.where(D['st'][r],0,s[r]); T[r]=t
    return pr,sc,T
def f1(D,pr,ns=range(10)):
    tp=sum((pr[r]&(D['Y'][r]==1)).sum() for r in ns); return 2*tp/sum(pr[r].sum()+D['Y'][r].sum() for r in ns)
