"""Shared measurement helpers: indexes on precomputed vectors, metrics, query-cluster CIs.

Run the scripts of this directory from the repository root. Inputs that are not
redistributed go under work/: work/data/corpus60.jsonl (see data/corpus60.manifest.csv),
work/data/trec-covid and trec-covid-qrels (BEIR), work/data/data.tar.gz (SciFact),
work/data/co (published Cohere embed-english-v3 vectors of both collections) and
work/hf/nli (the pinned NLI cross-encoder). The prepare_* scripts fill work/cache/.
"""
import numpy as np, itertools, faiss
KEEP=[]
def norm(X):
    X=np.ascontiguousarray(X,dtype='f4').copy(); faiss.normalize_L2(X); return X
def hnsw(X,m=32,efc=200,threads=1,seed=1,order=None,seedpath='obj'):
    faiss.omp_set_num_threads(threads); i=faiss.IndexHNSWFlat(X.shape[1],m,faiss.METRIC_INNER_PRODUCT); i.hnsw.efConstruction=efc
    if seedpath=='obj': i.hnsw.rng=faiss.RandomGenerator(int(seed))
    elif seedpath=='attr':
        try: i.hnsw.rng.seed=int(seed)
        except AttributeError: pass
    i.add(X if order is None else X[order]); return i
def ivfpq(X,nlist=256,m=8,threads=1,seed=1,nbits=8,opq=False):
    faiss.omp_set_num_threads(threads); q=faiss.IndexFlatIP(X.shape[1]); i=faiss.IndexIVFPQ(q,X.shape[1],nlist,m,nbits,faiss.METRIC_INNER_PRODUCT); i.cp.seed=int(seed); i.train(X); i.add(X); KEEP.append(q); return i
def order_ids(S,I,rank):   # library ordering: score rounded 9 dp desc, then chunk id
    out=[]
    for s,p in zip(S,I):
        z=[(-round(float(a),9),rank[b],b) for a,b in zip(s,p) if b>=0]; z.sort(); out.append([b for *_,b in z])
    return out
def exact(X,Q,k,rank):
    P=np.round(Q.astype('f8')@X.astype('f8').T,9); out=[]
    for s in P:
        t=np.partition(-s,k-1)[k-1]; c=np.flatnonzero(-s<=t); out.append(sorted(c,key=lambda i:(-s[i],rank[i]))[:k])
    return [[int(i) for i in o] for o in out]
def rbo(a,b,p=.9):
    A=set();B=set();t=0;d=max(len(a),len(b))
    for i in range(1,d+1):
        if i<=len(a):A.add(a[i-1])
        if i<=len(b):B.add(b[i-1])
        t+=len(A&B)/i*p**(i-1)
    return t*(1-p)/(1-p**d)
def summarise(ref,runs,B=2000):
    """runs[b][q] -> per-query means; CI by resampling queries (builds nested, kept whole)."""
    nq=len(ref); M=np.zeros((nq,6))
    for q in range(nq):
        r=set(ref[q]); L=[x[q] for x in runs]; P=list(itertools.combinations(L,2))
        M[q]=[np.mean([len(r&set(l))/len(r) for l in L]), np.mean([len(set(a)&set(b))/max(1,len(set(a)|set(b))) for a,b in P]),
              np.mean([set(a)==set(b) for a,b in P]), np.mean([a==b for a,b in P]), np.mean([rbo(a,b) for a,b in P]), np.mean([rbo(ref[q],l) for l in L])]
    g=np.random.default_rng(0); I=g.integers(0,nq,(B,nq)); D=M[I].mean(1); lo,hi=np.percentile(D,[2.5,97.5],axis=0)
    N=['esf','ess','set_identical','order_identical','rbo_builds','rbo_exact']
    d={n:[round(float(M[:,j].mean()),4),round(float(lo[j]),4),round(float(hi[j]),4)] for j,n in enumerate(N)}
    d['worst_query_esf']=round(float(M[:,0].min()),4); d['worst_query_ess']=round(float(M[:,1].min()),4); d['per_query']=M.round(4).tolist(); return d
