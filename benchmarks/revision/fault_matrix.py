"""Fault-injection matrix over 34 queries: how often the evidence changes, how often verify rejects, which field it names (1.0.0 and 1.1.0)."""
import sys,json,copy,importlib.util,numpy as np
sys.path.insert(0,'./src')
from evidentiaslr import Corpus,Retriever,HashEmbedder,FlatIndex,build_index,issue,verify
from evidentiaslr.chunking import CHUNKERS
from evidentiaslr.corpus import Record
from evidentiaslr.determinism import enforce,DeterminismConfig
import evidentiaslr.certificate as cert11, types
src=open('../EvidentiaSLR-1.0.0/src/evidentiaslr/certificate.py').read().replace('from .determinism','from evidentiaslr.determinism').replace('from .retrieve','from evidentiaslr.retrieve')
old=types.ModuleType('cert10'); sys.modules['cert10']=old; exec(compile(src,'cert10','exec'),old.__dict__)
enforce(DeterminismConfig(seed=42)); Q=json.load(open('./scale_queries.json')); C0=Corpus.from_jsonl('work/data/corpus60.jsonl'); TS=CHUNKERS['tei-section']
def ret(c=C0,e=None,ch=None,ix=None,**k):
    det=k.pop('det',None); return Retriever(c,e or HashEmbedder(dimension=384),chunker=ch or TS(max_words=180),index=ix or FlatIndex(),**k).prepare(with_lexical=True)
R0=ret(); K=dict(k=10,mode='hybrid'); base=[R0.retrieve(q,**K) for q in Q]; certs=[issue(b,corpus_size=len(C0)).as_dict() for b in base]; rows=[]
def test(name,evs,size=None,certs=certs,det=None,env=None,base=base):
    ch=rej10=rej11=warn=sett=0; n10={};n11={};nw={}
    for c,b,e in zip(certs,base,evs):
        ch+=b.chunk_ids!=e.chunk_ids; v0=old.verify(c,e,corpus_size=size or len(C0)); v1=verify(c,e,corpus_size=size or len(C0),determinism=det,environment=env); rej10+=not v0.ok; rej11+=not v1.ok; warn+=bool(v1.warnings); sett+=v1.level=='set'
        for m in v0.mismatches:n10[m]=n10.get(m,0)+1
        for m in v1.mismatches:n11[m]=n11.get(m,0)+1
        for m in v1.warnings:nw[m]=nw.get(m,0)+1
    rows.append(dict(fault=name,n=len(certs),evidence_changed=ch,rejected_100=rej10,rejected_110=rej11,warned_110=warn,order_only=sett,named_100=n10,named_110=n11,warnings_110=nw)); print(name,'changed',ch,'rej100',rej10,'rej110',rej11,'warn',warn,'orderonly',sett,n11,flush=True)
test('none (control)',[R0.retrieve(q,**K) for q in Q],det=DeterminismConfig())
recs=list(C0); c=Corpus(recs[1:]); r=ret(c); test('corpus: one record removed',[r.retrieve(q,**K) for q in Q],size=len(c))
import dataclasses
def edit(r):
    s=list(r.sections); n,b=s[0]; s[0]=(n,b+'.'); return dataclasses.replace(r,sections=tuple(s))
c=Corpus(recs[:5]+[edit(recs[5])]+recs[6:]); r=ret(c); test('corpus: one character added in one record',[r.retrieve(q,**K) for q in Q])
r=ret(ch=TS(max_words=170)); test('chunker: max_words 180 to 170',[r.retrieve(q,**K) for q in Q])
r=ret(e=HashEmbedder(dimension=384,ngram=5)); test('embedder: same dimension, n-gram 4 to 5',[r.retrieve(q,**K) for q in Q])
r=ret(ix=build_index('faiss-hnsw',seed=42)); test('index: flat to HNSW',[r.retrieve(q,**K) for q in Q])
test('query: trailing question mark',[R0.retrieve(q+'?',**K) for q in Q])
test('mode: hybrid to dense',[R0.retrieve(q,k=10,mode='dense') for q in Q])
test('k: 10 to 11',[R0.retrieve(q,k=11,mode='hybrid') for q in Q])
test('section filter: none to methods, same index',[R0.retrieve(q,section_filter=('methods',),**K) for q in Q])
test('corpus size recorded wrongly',base,size=75)
for p in (5,4,3): r=ret(e=HashEmbedder(dimension=384,precision=p)); test(f'vector precision 6 to {p}',[r.retrieve(q,**K) for q in Q],det=DeterminismConfig(vector_precision=p))
class Hidden(HashEmbedder):
    fingerprint=HashEmbedder(dimension=384).fingerprint
for p in (5,3): r=ret(e=Hidden(dimension=384,precision=p)); test(f'vector precision 6 to {p}, not declared',[r.retrieve(q,**K) for q in Q])
for p in (6,3): r=ret(ix=FlatIndex(score_precision=p)); test(f'score precision 9 to {p}',[r.retrieve(q,**K) for q in Q],det=DeterminismConfig(score_precision=p))
test('determinism seed 42 to 7',base,det=DeterminismConfig(seed=7))
sw=[]
for b in base:
    e=copy.deepcopy(b); e.chunks[2],e.chunks[3]=e.chunks[3],e.chunks[2]; sw.append(e)
test('tie order: ranks 3 and 4 swapped',sw)
r=ret(Corpus(recs[::-1])); test('corpus file read in reverse order',[r.retrieve(q,**K) for q in Q])
env=copy.deepcopy(certs[0]['environment']); env['versions']['numpy']='9.9.9'; test('NumPy version changed, evidence identical',base,env=env)
env=copy.deepcopy(certs[0]['environment']); env['machine']='arm64'; test('machine changed, evidence identical',base,env=env)
ed=copy.deepcopy(certs)
for c in ed: c['evidence']['chunk_ids'][0]='0'*20
test('certificate edited: one chunk id replaced, digest left',base,certs=ed)
fg=copy.deepcopy(certs)
for c in fg: c['evidence']['chunk_ids'][0]='0'*20; c['evidence']['digest']=cert11.evidence_digest(c['evidence']['chunk_ids'])
test('certificate forged: chunk id and digest replaced',base,certs=fg)
ts=copy.deepcopy(certs)
for c in ts: c['created_at']='2020-01-01T00:00:00+00:00'
test('certificate edited: date changed',base,certs=ts)
json.dump(rows,open('results/revision/e4.json','w'),indent=1)
