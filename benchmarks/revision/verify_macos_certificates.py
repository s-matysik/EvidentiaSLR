"""Cross-hardware: verify the certificates issued on macOS arm64; then dump MiniLM vectors for the section-level index."""
import sys,json,os,numpy as np,platform
sys.path.insert(0,os.environ.get('EV_SRC','./src'))
import torch
from evidentiaslr import Corpus,Retriever,FlatIndex,HashEmbedder,verify
from evidentiaslr.chunking import CHUNKERS
from evidentiaslr.determinism import enforce,DeterminismConfig
from evidentiaslr.embed import SentenceTransformerEmbedder
D=os.environ.get('EV','work'); tag=sys.argv[1]; enforce(DeterminismConfig(seed=42))
c=Corpus.from_jsonl(D+'/data/corpus60.jsonl'); q='what methods and sample size were used'; out={'tag':tag,'machine':platform.machine(),'cap':torch.backends.cpu.get_cpu_capability(),'torch':torch.__version__}
bs=int(os.environ.get('EV_BS','32')); e=SentenceTransformerEmbedder(batch_size=bs)
for n,em in (('hash',HashEmbedder(dimension=384)),('sbert',e)):
    if n=='hash' and tag!='base': continue
    r=Retriever(c,em,chunker=CHUNKERS['tei-section'](keep_sections=('methods',)),index=FlatIndex()).prepare(with_lexical=True)
    ev=r.retrieve(q,k=10,mode='hybrid',section_filter=('methods',)); v=verify(json.load(open(f'{D}/res/results/case_study60_{n}.cert.json')),ev,corpus_size=len(c)); out[n]=v.as_dict(); print(tag,n,v.ok,v.level,v.mismatches,v.warnings,flush=True)
Q=json.load(open(D+'/repo/scale_queries.json')); r=Retriever(c,e,chunker=CHUNKERS['tei-section'](),index=FlatIndex()).prepare()
np.savez_compressed(f'{D}/x/e5_{tag}.npz',X=r._vectors,Q=np.vstack([e.encode([s]) for s in Q]),raw=e._model.encode([x.text for x in r.chunks][:400],batch_size=bs))
json.dump(out,open(f'{D}/x/e5_{tag}.json','w'),indent=1)
