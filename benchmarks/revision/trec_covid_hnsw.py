"""TREC-COVID (171,332 abstracts, 50 topics, pooled human judgements), Cohere embed-english-v3 vectors: fidelity vs relevance, stability, crossover latency."""
import sys,json,glob,time,numpy as np,os
sys.path.insert(0,'benchmarks/revision'); from measure import *; import pandas as pd
C='work/cache/'; X=norm(np.load(C+'co_trec.npy')); Q=norm(np.load(C+'co_trecq.npy')); ids=json.load(open(C+'co_trec_ids.json')); qid=json.load(open(C+'co_trecq_ids.json')); assert len(X)==len(ids)
rk=np.argsort(np.argsort(np.array(ids))); q=pd.read_csv('work/data/trec-covid-qrels/test.tsv',sep='\t'); rel={}
for a,b,s in q.itertuples(index=False): rel.setdefault(str(a),{})[str(b)]=max(0,int(s))
K=20; ref=exact(X,Q,K,rk); out={'n':len(X),'faiss':faiss.__version__,'rows':[]}
def meas(run):
    r=[]
    for i,l in enumerate(run):
        R=rel[qid[i]]; g=[R.get(ids[d],0) for d in l]; ide=sorted(R.values(),reverse=True)[:K]; dc=lambda z:sum((2**v-1)/np.log2(j+2) for j,v in enumerate(z)); r.append([dc(g)/dc(ide),sum(v>0 for v in g)/K])
    return np.array(r)
E0=meas(ref); out['exact']=dict(ndcg20=float(E0[:,0].mean()),p20=float(E0[:,1].mean()),judged=float(np.mean([[ids[d] in rel[qid[i]] for d in l] for i,l in enumerate(ref)]))); print(out['exact'],flush=True)
def rec(name,runs):
    d=summarise(ref,runs); d.pop('per_query'); A=np.stack([meas(r) for r in runs]) # builds,q,2
    dn=A[...,0].mean(0)-E0[:,0]; g=np.random.default_rng(0); I=g.integers(0,len(Q),(5000,len(Q))); ci=np.percentile(dn[I].mean(1),[2.5,97.5]).round(4).tolist()
    lost=[(i,x) for r in runs for i,l in enumerate(r) for x in set(ref[i])-set(l)]; lr=np.mean([rel[qid[i]].get(ids[x],0)>0 for i,x in lost]) if lost else None
    pos=np.mean([ref[i].index(x)+1 for i,x in lost]) if lost else None
    # gauge R&R: topic = part, build = repeat measurement of one configuration
    y=A[...,0]; b,n=y.shape; msw=y.var(0,ddof=1).mean(); msb=b*y.mean(0).var(ddof=1); vp=max(0,(msb-msw)/b); d.update(name=name,ndcg20=round(float(y.mean()),4),d_ndcg=round(float(dn.mean()),4),d_ndcg_ci=ci,p20=round(float(A[...,1].mean()),4),lost=len(lost),lost_relevant=None if lr is None else round(float(lr),3),lost_mean_rank=None if pos is None else round(float(pos),1),grr_pct_study_var=round(100*float(np.sqrt(msw/(msw+vp))),2),repeat_sd_ndcg=round(float(np.sqrt(msw)),5)); 
    d['max_abs_topic_dndcg']=round(float(np.abs(A[...,0]-E0[:,0]).max()),4); out['rows'].append(d); print({k:v for k,v in d.items()},flush=True)
B=5; EF=(20,64,128,256,512,1024); NP=(8,64); runs={}; bt=[]
for b in range(1,B+1):
    s=time.time(); i=hnsw(X,seed=b,threads=4); bt.append(time.time()-s); print('build',b,round(bt[-1]),flush=True)
    for ef in EF: i.hnsw.efSearch=ef; runs.setdefault(f'HNSW M=32 efC=200 efS={ef}',[]).append(order_ids(*i.search(Q,K),rk))
    if b==1: faiss.write_index(i,C+'trec_h1.idx')
    del i
out['hnsw_build_s']=bt
for k,r in list(runs.items()): rec(k,r)
json.dump(out,open('results/revision/e8.json','w'),indent=1)
for m in (8,128):
    runs={}
    for b in range(1,B+1):
        i=ivfpq(X,nlist=1024,m=m,seed=b,threads=4)
        for np_ in NP: i.nprobe=np_; runs.setdefault(f'IVF-PQ nlist=1024 m={m} nprobe={np_}',[]).append(order_ids(*i.search(Q,K),rk))
    for k,r in runs.items(): rec(k,r)
json.dump(out,open('results/revision/e8.json','w'),indent=1); print('E8DONE')
