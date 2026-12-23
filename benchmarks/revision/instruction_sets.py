import numpy as np,json
L=lambda t:np.load(f'results/revision/e5arm_{t}.npz'); a=L('x86_t29'); ids=a['ids']; out={}
rk=np.argsort(np.argsort(ids))
def top(X,Q,k,p):
    S=Q.astype('f8')@X.astype('f8').T; S=np.round(S,p) if p else S
    return [sorted(np.argpartition(-r,60)[:60],key=lambda i:(-r[i],rk[i]))[:k] for r in S]
for t in('avx2','sse','t213'):
    b=L(t); d=np.abs(a['X']-b['X']); r=dict(vec_components_differ=float((d>1e-7).mean()),max_diff=float(d.max()))
    for k in(10,20):
        for p in (9,6):
            u,v=top(a['X'],a['Q'],k,p),top(b['X'],b['Q'],k,p); r[f'k{k}_p{p}_order']=sum(x==y for x,y in zip(u,v)); r[f'k{k}_p{p}_set']=sum(set(x)==set(y) for x,y in zip(u,v))
    out[t]=r; print(t,r)
# margin: score gap at the k cut and smallest gap in the top k
S=a['Q'].astype('f8')@a['X'].astype('f8').T; s=-np.sort(-S,1)[:,:21]; g=s[:,:20]-s[:,1:21]; print('smallest gap',g.min(),'median',np.median(g)); out['min_gap']=float(g.min())
json.dump(out,open('results/revision/e5_isa.json','w'),indent=1)
