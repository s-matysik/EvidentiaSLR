import sys,json,numpy as np
sys.path.insert(0,'./src')
from evidentiaslr import Corpus,HashEmbedder,Retriever
from evidentiaslr.chunking import build_chunker
from evidentiaslr.embed import SentenceTransformerEmbedder
import torch
tag,path=sys.argv[1],sys.argv[2]
c=Corpus.from_jsonl(path); Q=json.load(open('./scale_queries.json')); ch=build_chunker('fixed',size=60,overlap=12).chunk_corpus(c)
print(tag,c.corpus_hash[:16],len(c),len(ch),flush=True)
T=[x.text for x in ch]; json.dump({'ids':[x.chunk_id for x in ch],'rec':[x.record_id for x in ch],'span':[[x.start,x.end] for x in ch],'hash':c.corpus_hash},open(f'work/cache/{tag}_meta.json','w'))
for n,e in (('hash',HashEmbedder(dimension=384)),('sbert',SentenceTransformerEmbedder())):
    np.save(f'work/cache/{tag}_{n}.npy',e.encode(T)); np.save(f'work/cache/{tag}_{n}_q.npy',np.vstack([e.encode([q]) for q in Q])); print(n,'ok',flush=True)
