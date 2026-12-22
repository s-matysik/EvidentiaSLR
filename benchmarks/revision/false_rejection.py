"""False rejection: issue a certificate from build i, verify an honest re-run j of the same configuration (same seed)."""
import sys,json,itertools,numpy as np,time
sys.path.insert(0,'./src'); import faiss
from evidentiaslr import Corpus,Retriever,HashEmbedder,FlatIndex,build_index,issue,verify
from evidentiaslr.chunking import build_chunker
from evidentiaslr.determinism import enforce,DeterminismConfig
enc=sys.argv[1]; C='work/cache/'; meta=json.load(open(C+'c60_meta.json')); Q=json.load(open('./scale_queries.json'))
X=np.load(f'{C}c60_{enc}.npy'); XQ=np.load(f'{C}c60_{enc}_q.npy')
class Cached:
    dimension=384
    fingerprint={'hash':HashEmbedder(dimension=384).fingerprint,'sbert':'sbert/sentence-transformers/all-MiniLM-L6-v2(cached)'}[enc]
    def encode(s,t): return X if len(t)==len(X) else XQ[[Q.index(x) for x in t]]
corpus=Corpus.from_jsonl('work/data/corpus60.jsonl'); ch=build_chunker('fixed',size=60,overlap=12); chunks=ch.chunk_corpus(corpus)
class CC: 
    spec=ch.spec
    def chunk_corpus(s,c): return chunks
def runs(mk,n=10):
    R=[]
    for b in range(n):
        r=Retriever(corpus,Cached(),chunker=CC(),index=mk(b)).prepare(); R.append([r.retrieve(q,k=20) for q in Q])
    return R
H=lambda t,ef:(lambda b:build_index('faiss-hnsw',m=32,ef_construction=200,ef_search=ef,threads=t,seed=42))
P=lambda t,m,np_:(lambda b:build_index('faiss-ivfpq',nlist=256,m=m,nprobe=np_,threads=t,seed=42))
def shared(t,efs):   # one build per repetition, searched at several efS values through the library index
    R={ef:[] for ef in efs}
    for b in range(6):
        ix=H(t,efs[0])(b); r=Retriever(corpus,Cached(),chunker=CC(),index=ix).prepare()
        for ef in efs:
            ix.ef_search=ef; ix._index.hnsw.efSearch=ef; R[ef].append([r.retrieve(q,k=20) for q in Q])
    return R
NEW=faiss.__version__.startswith('1.16')
cfg={'HNSW 8 threads':(8,(64,512))} if NEW else {'flat':lambda b:FlatIndex(),'HNSW 1 thread':(1,(64,)),'HNSW 8 threads':(8,(64,512)),'IVF-PQ m=8, nprobe=8, 1 thread':P(1,8,8),'IVF-PQ m=96, nprobe=32, 8 threads':P(8,96,32),'LSH 12 bits, 4 tables':lambda b:build_index('lsh',n_bits=12,n_tables=4,seed=42)}
def items():
    for n,m in cfg.items():
        if isinstance(m,tuple):
            for ef,R in shared(*m).items(): yield f'{n}, efS={ef}',R
        else: yield n,runs(m,3 if n=='flat' else 6)
out={'faiss':faiss.__version__,'encoder':enc,'rows':[]}
for name,R in items():
    s=time.time()
    rq=[];sq=[];J=[];named={}
    for q in range(len(Q)):
        cert=[issue(r[q],corpus_size=len(corpus)).as_dict() for r in R]; a=[];b=[]
        for i,j in itertools.permutations(range(len(R)),2):
            v=verify(cert[i],R[j][q],corpus_size=len(corpus)); a.append(not v.ok); b.append(v.level=='failed'); J.append(v.agreement['jaccard'])
            for m in v.mismatches: named[m]=named.get(m,0)+1
        rq.append(np.mean(a)); sq.append(np.mean(b))
    g=np.random.default_rng(0); I=g.integers(0,len(Q),(2000,len(Q))); ci=lambda z:[round(float(x),4) for x in np.percentile(np.array(z)[I].mean(1),[2.5,97.5])]
    n=len(R)*(len(R)-1)*len(Q); d=dict(name=name,builds=len(R),verifications=n,false_reject=round(float(np.mean(rq)),4),fr_ci=ci(rq),set_level_reject=round(float(np.mean(sq)),4),sr_ci=ci(sq),mean_jaccard=round(float(np.mean(J)),4),named=named); out['rows'].append(d); print(faiss.__version__,enc,d,round(time.time()-s),flush=True)
json.dump(out,open(f'results/revision/e3_{enc}_{faiss.__version__}.json','w'))
