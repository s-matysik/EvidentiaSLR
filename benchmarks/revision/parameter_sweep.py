"""Parameter sweep on the 10,818-chunk corpus: properly seeded builds."""
import sys,json,numpy as np,time
sys.path.insert(0,'benchmarks/revision'); from measure import *
tag,enc=sys.argv[1],sys.argv[2]; C='work/cache/'; X=norm(np.load(f'{C}{tag}_{enc}.npy')); Q=norm(np.load(f'{C}{tag}_{enc}_q.npy')); ids=json.load(open(C+tag+'_meta.json'))['ids']
rk=np.argsort(np.argsort(np.array(ids))); K=20; ref=exact(X,Q,K,rk); out=[]; B=10
def rec(**kw):
    runs=kw.pop('runs'); d=summarise(ref,runs); d.pop('per_query'); d.update(kw); d['builds']=len(runs); out.append(d)
    print(enc,kw,'esf',d['esf'][0],'worst',d['worst_query_esf'],'ess',d['ess'][0],'set',d['set_identical'][0],'ord',d['order_identical'][0],'rbo',d['rbo_builds'][0],flush=True)
ONLY=len(sys.argv)>3
for m,efc in () if ONLY else ((32,200),(8,200),(16,200),(64,200),(32,40),(32,500)):
    I=[hnsw(X,m=m,efc=efc,threads=4,seed=b) for b in range(1,(B if (m,efc)==(32,200) or enc=='hash' else 5)+1)]
    for ef in ((20,32,64,128,256,512,1024) if (m,efc)==(32,200) else (64,256)):
        r=[]
        for i in I: i.hnsw.efSearch=ef; r.append(order_ids(*i.search(Q,K),rk))
        rec(backend='hnsw',M=m,efC=efc,efS=ef,runs=r)
for nlist,m in ((256,8),(256,48),(256,96),(100,96),(256,192)):
    I=[ivfpq(X,nlist=nlist,m=m,threads=4,seed=b) for b in range(1,B+1)]
    for np_ in ((1,8,32,128,256) if nlist==256 and m in(8,96) else (8,32)):
        r=[]
        for i in I: i.nprobe=np_; r.append(order_ids(*i.search(Q,K),rk))
        rec(backend='ivfpq',nlist=nlist,m=m,nprobe=np_,runs=r)
sys.path.insert(0,'./src'); from evidentiaslr import build_index
pos={c:i for i,c in enumerate(ids)}
for bits,tab in ((12,4),(8,4),(8,16),(6,16),(4,16)):
    r=[]
    for b in range(1,B+1):
        i=build_index('lsh',n_bits=bits,n_tables=tab,seed=b); i.build(X.astype('f8'),ids); r.append([[pos[c] for c,_ in i.search(q,K)] for q in Q])
    rec(backend='lsh',bits=bits,tables=tab,runs=r)
json.dump(out,open(f'results/revision/e2_{tag}_{enc}{"_ann" if ONLY else ""}.json','w'),indent=1); print('E2DONE')
