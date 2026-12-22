import sys,json,platform,os
R="/ev" if os.path.isdir("/ev") else "work"
for p in (["/ev/arm","/ev/arm2","/ev/arm3"] if R=="/ev" else [])+[R+"/repo/src"]: sys.path.insert(0,p)
import numpy as np
import torch; torch.set_num_threads(1)
from evidentiaslr import Corpus
from evidentiaslr.chunking import CHUNKERS
from evidentiaslr.embed import SentenceTransformerEmbedder
from evidentiaslr.determinism import enforce,DeterminismConfig
enforce(DeterminismConfig()); tag=sys.argv[1]; import os; r='/ev' if os.path.isdir('/ev') else 'work'
c=Corpus.from_jsonl(r+'/data/corpus60.jsonl'); e=SentenceTransformerEmbedder(); ch=CHUNKERS['tei-section'](keep_sections=('methods',)).chunk_corpus(c)
Q=json.load(open(r+'/repo/scale_queries.json')); print(platform.machine(),torch.__version__,torch.backends.cpu.get_cpu_capability(),len(ch),flush=True)
qv=np.vstack([e.encode([s]) for s in Q]); V=[]
for i in range(0,len(ch),64): V.append(e.encode([x.text for x in ch[i:i+64]])); print(i,flush=True)
np.savez(f'{r}/x/e5arm_{tag}.npz',X=np.vstack(V),Q=qv,ids=np.array([x.chunk_id for x in ch])); print('ARMDONE')
