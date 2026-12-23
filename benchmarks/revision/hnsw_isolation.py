import sys,json,numpy as np,faiss,time
sys.path.insert(0,'benchmarks/revision'); from measure import *
enc=sys.argv[1]; C='work/cache/'; X=norm(np.load(f'{C}c60_{enc}.npy')); Q=norm(np.load(f'{C}c60_{enc}_q.npy')); ids=json.load(open(C+'c60_meta.json'))['ids']
rk=np.argsort(np.argsort(np.array(ids))); K=20; ref=exact(X,Q,K,rk); out=[]
full=len(sys.argv)>2
def cell(name,mk,n=10):
    s=time.time(); runs=[];ho=[]
    for b in range(1,n+1):
        i,inv=mk(b); i.hnsw.efSearch=64; faiss.omp_set_num_threads(1); S,I=i.search(Q,K)
        if inv is not None: I=np.where(I>=0,inv[I],-1)
        runs.append(order_ids(S,I,rk)); ho.append(hash(faiss.vector_to_array(i.hnsw.neighbors).tobytes()))
    d=summarise(ref,runs); d.pop('per_query') ; d.update(name=name,faiss=faiss.__version__,encoder=enc,builds=n,distinct_graphs=len(set(ho))); out.append(d)
    print(faiss.__version__,enc,name,'esf',d['esf'][0],'ess',d['ess'][0],'set',d['set_identical'][0],'ord',d['order_identical'][0],'graphs',len(set(ho)),round(time.time()-s),flush=True)
g=lambda b:np.random.default_rng(b).permutation(len(X))
cell('t1_seed-attr_vary',lambda b:(hnsw(X,seed=b,seedpath='attr'),None))
cell('t1_seed-obj_fixed',lambda b:(hnsw(X,seed=1),None))
cell('t8_seed-obj_fixed',lambda b:(hnsw(X,seed=1,threads=8),None))
if full:
    cell('t1_seed-obj_vary',lambda b:(hnsw(X,seed=b),None))
    def perm(b): o=g(b); return hnsw(X,seed=1,order=o),o
    cell('t1_seed-fixed_order-vary',perm)
    for t in (2,4): cell(f't{t}_seed-obj_fixed',lambda b:(hnsw(X,seed=1,threads=t),None))
    cell('t8_seed-obj_vary',lambda b:(hnsw(X,seed=b,threads=8),None))
json.dump(out,open(f'results/revision/e1_{enc}_{faiss.__version__}.json','w'),indent=1)
