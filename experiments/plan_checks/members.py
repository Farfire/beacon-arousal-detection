import sys; from lib import *
from sklearn.metrics import average_precision_score as AP
Ds={p:load(p) for p in ['v1','lono','cv10']}; ms=list(Ds['lono']['folds'][0][2])
print('nights used to fit: V1 5-6 (60k s sample), LONO 7, CV10 9. AP and exact-threshold F1')
rows=[]
for m in ms:
    r=[]
    for p,D in Ds.items():
        pr,sc,_=score(D,{m:1.}); y=np.concatenate([D['Y'][i] for i in range(10)]); r+=[AP(y,np.concatenate([sc[i] for i in range(10)])),f1(D,pr)]
    rows.append(r); print(f'{m:18s}',' '.join('%.4f/%.4f'%(r[i],r[i+1]) for i in (0,2,4)))
print('mean change LONO->CV10 AP %.4f F1 %.4f'%tuple(np.mean([[r[4]-r[2],r[5]-r[3]] for r in rows],0)))
D=Ds['lono']; L={m:np.concatenate([z[m][v[0]] for v,c,z in D['folds']]) for m in ms}; k=np.max([L[m] for m in ms],0)>-3
C=np.corrcoef([np.clip(L[m][k],-8,8) for m in ms]); print('mean correlation to the others (seconds in play)',{m:round((C[i].sum()-1)/(len(ms)-1),3) for i,m in enumerate(ms)})
i=[ms.index(m) for m in OSF]; j=[a for a in range(len(ms)) if a not in i]; print('inside own %.3f, own vs OSF %.3f, inside OSF %.3f'%((C[np.ix_(j,j)].sum()-len(j))/(len(j)*(len(j)-1)),C[np.ix_(j,i)].mean(),(C[np.ix_(i,i)].sum()-4)/12))
