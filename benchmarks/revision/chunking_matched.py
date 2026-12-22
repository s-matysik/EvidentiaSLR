"""Chunking axis against rebuild axis on one scale: pairwise span Jaccard, 34 queries, equal and unequal chunk sizes."""
import sys,json,itertools,numpy as np,os,time
sys.path.insert(0,'./src'); os.environ['HF_HUB_OFFLINE']='1'
from evidentiaslr import Corpus,Retriever,HashEmbedder,FlatIndex,build_index
from evidentiaslr.chunking import build_chunker
from evidentiaslr.metrics import span_agreement
from evidentiaslr.determinism import enforce,DeterminismConfig
enforce(DeterminismConfig()); enc=sys.argv[1]; C=Corpus.from_jsonl(sys.argv[2]); tag=sys.argv[3]; Q=json.load(open('./scale_queries.json'))
if enc=='hash': E=HashEmbedder(dimension=384)
else:
    from evidentiaslr.embed import SentenceTransformerEmbedder; import torch; torch.set_num_threads(4); E=SentenceTransformerEmbedder(batch_size=64)
class Memo:
    dimension=384; fingerprint=E.fingerprint; d={}
    def encode(s,t):
        new=[x for x in dict.fromkeys(t) if x not in s.d]
        if new:
            for x,v in zip(new,E.encode(new)): s.d[x]=v
        return np.vstack([s.d[x] for x in t])
M=Memo(); CH={'fixed 60/12':('fixed',dict(size=60,overlap=12)),'fixed 60/18':('fixed',dict(size=60,overlap=18)),'sentence 60':('sentence',dict(max_words=60)),'tei-section 60':('tei-section',dict(max_words=60)),'recursive 400/80 chars':('recursive',dict(chunk_size=400,overlap=80)),'fixed 180/36':('fixed',dict(size=180,overlap=36)),'tei-section 180':('tei-section',dict(max_words=180))}
if enc=='hash': CH['semantic 90']=('semantic',dict(percentile=90,embedder=M))
ev={};R={};info={}
for n,(k,p) in CH.items():
    s=time.time(); r=Retriever(C,M,chunker=build_chunker(k,**p),index=FlatIndex()).prepare(); R[n]=r; ev[n]=[r.retrieve(q,k=10) for q in Q]; w=[len(c.text.split()) for c in r.chunks]; info[n]=dict(chunks=len(w),median_words=float(np.median(w)),covered_chars=float(np.mean([span_agreement(e,e).covered_a for e in ev[n]]))); print(tag,enc,n,info[n],round(time.time()-s),flush=True)
g=np.random.default_rng(0); I=g.integers(0,len(Q),(2000,len(Q)))
def st(v): v=np.array(v); return dict(mean=round(float(v.mean()),4),ci=np.percentile(v[I].mean(1),[2.5,97.5]).round(4).tolist(),median=round(float(np.median(v)),4))
out={'info':info,'chunker_pairs':{},'rebuild':{}}
for a,b in itertools.combinations(CH,2):
    z=[span_agreement(x,y) for x,y in zip(ev[a],ev[b])]; la,lb=[np.array([getattr(q,k) for q in z],float) for k in('covered_a','covered_b')]; out['chunker_pairs'][f'{a} | {b}']={**st([q.span_jaccard for q in z]),'record':round(float(np.mean([q.record_jaccard for q in z])),4),'max_possible':round(float(np.mean(np.minimum(la,lb)/np.maximum(la,lb))),4),'containment':round(float(np.mean([q.covered_both/max(1,min(q.covered_a,q.covered_b)) for q in z])),4)}
import copy
for n in ('fixed 60/12','tei-section 180'):
    for lab,mk in {'HNSW efS=64':lambda b:build_index('faiss-hnsw',seed=b,ef_search=64),'HNSW efS=512':lambda b:build_index('faiss-hnsw',seed=b,ef_search=512),'LSH 6 bits, 4 tables':lambda b:build_index('lsh',n_bits=6,n_tables=4,seed=b)}.items():
        X=[]
        for b in range(1,6):
            r=copy.copy(R[n]); r.index=mk(b); r.index.build(R[n]._vectors,[c.chunk_id for c in r.chunks]); X.append([r.retrieve(q,k=10) for q in Q])
        out['rebuild'][f'{n} | {lab}']={**st([np.mean([span_agreement(a[q],b[q]).span_jaccard for a,b in itertools.combinations(X,2)]) for q in range(len(Q))]),'vs_exact':st([np.mean([span_agreement(a[q],ev[n][q]).span_jaccard for a in X]) for q in range(len(Q))])}; print(n,lab,out['rebuild'][f'{n} | {lab}'],flush=True)
for k,v in out['chunker_pairs'].items(): print(k,v)
json.dump(out,open(f'results/revision/e10_{tag}_{enc}.json','w'),indent=1); print('E10DONE')
