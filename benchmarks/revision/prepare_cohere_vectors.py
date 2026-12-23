import pandas as pd,numpy as np,json,pyarrow.parquet as pq
C='work/cache/'; D='work/data/co/'
for n,f in (('trec','trec-covid_corpus_0000'),('trecq','trec-covid_queries_test'),('sf','scifact_corpus_0000'),('sfq','scifact_queries_test'),('sfqt','scifact_queries_train')):
    P=pq.ParquetFile(D+f+'.parquet'); ids=[];V=[]
    for b in P.iter_batches(8192):
        d=b.to_pydict() if False else b; cols=b.schema.names; e=[c for c in cols if 'emb' in c][0]; ids+=[str(x) for x in b.column('_id').to_pylist()]; a=b.column(e); V.append(np.asarray(a.values if hasattr(a,'values') else a.flatten(),dtype='f4').reshape(len(a),-1))
    V=np.vstack(V); np.save(C+f'co_{n}.npy',V); json.dump(ids,open(C+f'co_{n}_ids.json','w')); print(n,cols,V.shape,V.dtype,np.linalg.norm(V[:3],axis=1),flush=True)
