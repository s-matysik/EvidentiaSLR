"""Latency against corpus size: 7 interleaved rounds, one process, nothing else running. Reports the median of round medians and its range."""
import sys,json,time,os,numpy as np,platform
sys.path.insert(0,'benchmarks/revision'); sys.path.insert(0,'./src'); from measure import *; from evidentiaslr import FlatIndex
C='work/cache/'; R=7; out=[]; G=np.random.default_rng(0)
def bench(label,n,dim,fns,Q,info={}):
    T={k:[] for k in fns}
    for f in fns.values():
        for q in Q[:5]: f(q)
    for r in range(R):
        for k in G.permutation(list(fns)):
            t=[]
            for q in Q: s=time.perf_counter(); fns[k](q); t.append(1e3*(time.perf_counter()-s))
            T[k].append((np.median(t),np.percentile(t,95)))
    for k,v in T.items():
        m=np.array(v); d=dict(set=label,n=n,dim=dim,method=k,median_ms=round(float(np.median(m[:,0])),3),lo=round(float(m[:,0].min()),3),hi=round(float(m[:,0].max()),3),p95=round(float(np.median(m[:,1])),3),**info.get(k,{})); out.append(d); print(d,flush=True)
def fs(i,th,ef=None,k=20):
    def f(q):
        faiss.omp_set_num_threads(th)
        if ef: i.hnsw.efSearch=ef
        return i.search(q[None],k)
    return f
def make(X,h=None,lib=True):
    n=len(X); fl=faiss.IndexFlatIP(X.shape[1]); fl.add(X); fns={}; info={}
    if lib: L=FlatIndex(); L.build(X,[f'{i:07d}' for i in range(n)]); fns['library exact (NumPy float64, 1 thread)']=lambda q:L.search(q,20)
    fns['FAISS flat, 1 thread']=fs(fl,1); fns['FAISS flat, 4 threads']=fs(fl,4)
    if h is not False:
        if h is None: s=time.time(); h=hnsw(X,seed=1,threads=4); b=round(time.time()-s,1)
        else: b=None
        for ef in (64,512): fns[f'HNSW efS={ef}, 1 thread']=fs(h,1,ef); info[f'HNSW efS={ef}, 1 thread']=dict(build_s=b)
    return fns,info
X=norm(np.load(C+'c60_hash.npy')); Q=norm(np.load(C+'c60_hash_q.npy')); f,i=make(X); bench('74 articles',len(X),384,f,Q,i)
X=np.load(C+'co_trec.npy',mmap_mode='r'); Q=norm(np.load(C+'co_trecq.npy')); p=np.random.default_rng(1).permutation(len(X))
for n in (1000,10000,30000,100000):
    Y=norm(np.asarray(X[np.sort(p[:n])])); f,i=make(Y); bench('TREC-COVID sample',n,1024,f,Q,i); del f,Y
Y=norm(np.asarray(X)); f,i=make(Y,h=faiss.read_index(C+'trec_h1.idx')); bench('TREC-COVID',len(Y),1024,f,Q,i); del f,Y
g=np.random.default_rng(2); Y=norm(g.standard_normal((1000000,384),dtype='f4')); q=norm(g.standard_normal((20,384),dtype='f4')); f,i=make(Y,h=False); bench('synthetic',1000000,384,f,q,i)
json.dump(dict(cpu=open('/proc/cpuinfo').read().split('model name')[1].split('\n')[0],rows=out,faiss=faiss.__version__),open('results/revision/lat.json','w'),indent=1); print('LATDONE')
