"""Open corpus replication of the case study plus GROBID version drift."""
import sys,json,numpy as np,os
sys.path.insert(0,'./src'); os.environ['HF_HUB_OFFLINE']='1'
from evidentiaslr import *; from evidentiaslr import issue,verify,Corpus,Retriever,HashEmbedder,FlatIndex
from evidentiaslr.chunking import CHUNKERS; from evidentiaslr.metrics import span_agreement
from evidentiaslr.determinism import enforce,DeterminismConfig
enforce(DeterminismConfig()); Q=json.load(open('./scale_queries.json')); A=Corpus.from_jsonl('work/oa/corpus_g81.jsonl'); B=Corpus.from_jsonl('work/oa/corpus_g73.jsonl'); out={'stats':A.stats()}
def R(c,**k): return Retriever(c,HashEmbedder(dimension=384),chunker=CHUNKERS['tei-section'](max_words=180,**k),index=FlatIndex()).prepare(with_lexical=True)
a,b=R(A),R(B); ea=[a.retrieve(q,k=10,mode='hybrid') for q in Q]; eb=[b.retrieve(q,k=10,mode='hybrid') for q in Q]
bw=lambda c:[sum(len(t.split()) for _,t in r.sections) for r in c]
ta={r.doi or r.title:r for r in A}; tb={r.doi or r.title:r for r in B}; cm=set(ta)&set(tb)
out.update(hash81=A.corpus_hash,hash73=B.corpus_hash,records=[len(A),len(B)],median_words=[float(np.median(bw(A))),float(np.median(bw(B)))],chunks=[len(a.chunks),len(b.chunks)],same_key=len(cm),identical_records=sum(ta[k].record_id==tb[k].record_id for k in cm))
v=[verify(issue(x,corpus_size=len(A)).as_dict(),y,corpus_size=len(B)) for x,y in zip(ea,eb)]
out['rejected']=sum(not z.ok for z in v); out['named']=sorted({m for z in v for m in z.mismatches}); 
# text overlap: ids and offsets both depend on record content, so compare passages by word 8-grams
def grams(e):
    S=set()
    for c in e.chunks:
        w=c.text.lower().split(); S|={tuple(w[i:i+8]) for i in range(len(w)-7)}
    return S
o=[len(grams(x)&grams(y))/max(1,len(grams(x)|grams(y))) for x,y in zip(ea,eb)]; g=np.random.default_rng(0); I=g.integers(0,34,(2000,34)); out['text_jaccard']=[float(np.mean(o)),*np.percentile(np.array(o)[I].mean(1),[2.5,97.5]).tolist()]
v=[verify(issue(x,corpus_size=len(A)).as_dict(),R2) for x,R2 in zip(ea,[R(A).retrieve(q,k=10,mode='hybrid') for q in Q])] if False else None
c=issue(R(A,keep_sections=('methods',)).retrieve('what methods and sample size were used',k=10,mode='hybrid',section_filter=('methods',)),corpus_size=len(A)); c.save('work/oa/oa_hash.cert.json'); e2=R(Corpus.from_jsonl('work/oa/corpus_g81.jsonl'),keep_sections=('methods',)).retrieve('what methods and sample size were used',k=10,mode='hybrid',section_filter=('methods',)); out['cert']=verify(c.as_dict(),e2,corpus_size=len(A)).as_dict(); out['methods_chunks']=len(R(A,keep_sections=('methods',)).chunks)
print(json.dumps(out,indent=1)); json.dump(out,open('results/revision/e6.json','w'),indent=1)
