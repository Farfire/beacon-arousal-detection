import sys; from lib import *
from sklearn.metrics import average_precision_score as AP
for p in sys.argv[1:] or ['lono','cv10']:
    D=load(p); w=share(D['PLUS'],OSF,.25); pr,sc,T=score(D,w); Y=D['Y']; base=f1(D,pr)
    A={k:{r:pr[r].copy() for r in pr} for k in ['bound','start','end','nofa','nomiss']}
    es=[];ee=[];miss=[0,0];tot=[0,0];fa=0;fasec=0;ovfp=0;ovfn=0;missec=0;merge=0;split=0; hard=[]
    for r in range(10):
        P=runs(pr[r]);G=runs(Y[r]);
        for a,b in P:
            if not Y[r][a:b].any(): A['nofa'][r][a:b]=0; fa+=1; fasec+=b-a; A['bound'][r][a:b]=1
        ng=sum(sum(1 for a,b in G if a<d and b>c)>1 for c,d in P); merge+=ng
        for a,b in G:
            i=int(b-a>5); tot[i]+=1; h=[(c,d) for c,d in P if c<b and d>a]
            if not h: miss[i]+=1; missec+=b-a; A['nomiss'][r][a:b]=1; continue
            split+=len(h)>1; c,d=h[0][0],h[-1][1]; es.append(c-a);ee.append(d-b)
        # exact boundaries: keep detected events only at true extent, keep false alarms
        q=np.zeros(len(Y[r]),bool)
        for a,b in P:
            if not Y[r][a:b].any(): q[a:b]=1
        for a,b in G:
            if pr[r][a:b].any(): q[a:b]=1
        A['bound'][r]=q
        ov=q|0
        for a,b in P:
            if Y[r][a:b].any(): ovfp+=(~(Y[r][a:b]==1)).sum()
        for a,b in G:
            if pr[r][a:b].any(): ovfn+=(~pr[r][a:b]).sum()
    es,ee=map(np.array,(es,ee))
    tp=sum((pr[r]&(Y[r]==1)).sum() for r in range(10)); pp=sum(pr[r].sum() for r in range(10)); n=sum(Y[r].sum() for r in range(10))
    print(p,'F1 %.4f P %.4f R %.4f'%(base,tp/pp,tp/n),{k:round(f1(D,A[k]),4) for k in ['bound','nofa','nomiss']})
    print(' miss short/long',miss,tot,'missed s',missec,'FA runs',fa,'s',fasec,'overlap FP s',ovfp,'FN s',ovfn,'merged',merge,'split',split)
    print(' start err mean %.2f abs %.2f exact %.2f | end mean %.2f abs %.2f exact %.2f'%(es.mean(),abs(es).mean(),(es==0).mean(),ee.mean(),abs(ee).mean(),(ee==0).mean()), 'end abs>=3: %.2f'%(abs(ee)>=3).mean())
    # threshold headroom
    s=np.concatenate([sc[r] for r in range(10)]);y=np.concatenate([Y[r] for r in range(10)]);o=np.argsort(-s);tpc=np.cumsum(y[o]);print(' AP %.4f best single threshold (oracle) %.4f; best per night %.4f'%(AP(y,s),(2*tpc/(np.arange(1,len(s)+1)+y.sum())).max(), 0))
    pn={r:max(((lambda q:(2*(q&(Y[r]==1)).sum()/(q.sum()+Y[r].sum())))(sc[r]>=t)) for t in np.linspace(.15,.8,40)) for r in range(10)}
    print(' per night F1',[round(f1(D,pr,[r]),3) for r in range(10)],'oracle thr',[round(pn[r],3) for r in range(10)])
