"""Synthesis Divergence at scale: 300 SciFact dev claims, written and labelled by people, independent of any evidence set."""
import copy,sys,json,glob,tarfile,time,itertools,os,numpy as np
sys.path.insert(0,'benchmarks/revision'); from measure import *; import torch,pandas as pd
os.environ['HF_HUB_OFFLINE']='1'
from transformers import AutoTokenizer,AutoModelForSequenceClassification
sys.path.insert(0,'./src'); from evidentiaslr.synth import LexicalOverlapGrounding
torch.set_num_threads(4); C='work/cache/'
t=tarfile.open('work/data/data.tar.gz'); rd=lambda n:[json.loads(l) for l in t.extractfile('data/'+n)]
sf={str(d['doc_id']):d for d in rd('corpus.jsonl')}; claims=rd('claims_dev.jsonl'); print(len(claims))
XS=np.load(C+'co_sf.npy'); X=norm(np.vstack([XS,np.load(C+'co_trec.npy')])); ids=['s'+i for i in json.load(open(C+'co_sf_ids.json'))]+['t'+i for i in json.load(open(C+'co_trec_ids.json'))]; qi=json.load(open(C+'co_sfq_ids.json')); QV=np.load(C+'co_sfq.npy'); by={str(x['id']):x for x in claims}; claims=[by[i] for i in qi]
c=pd.read_parquet('work/data/trec-covid/corpus/corpus-00000-of-00001.parquet'); tt=(c['title'].fillna('')+'. '+c['text'].fillna('')).tolist()
text=lambda j:(sf[ids[j][1:]]['title']+'. '+' '.join(sf[ids[j][1:]]['abstract'])) if j<len(XS) else tt[j-len(XS)]
rk=np.argsort(np.argsort(np.array(ids))); Q=norm(QV); K=10; S={'exact':exact(X,Q,K,rk)}
for b in (1,2,3):
    i=hnsw(X,seed=b,threads=4)
    for ef in (64,256): i.hnsw.efSearch=ef; S[f'hnsw efS={ef} b{b}']=order_ids(*i.search(Q,K),rk)
    del i; i=ivfpq(X,nlist=1024,m=128,seed=b,threads=4); i.nprobe=8; S[f'ivfpq m=128 np=8 b{b}']=order_ids(*i.search(Q,K),rk); print('built',b,flush=True); del i
D='work/hf/nli'; tk=AutoTokenizer.from_pretrained(D); nli=AutoModelForSequenceClassification.from_pretrained(D).eval(); ref32=copy.deepcopy(nli); nli=nli.to(torch.bfloat16); ent=[int(k) for k,v in nli.config.id2label.items() if 'entail' in v.lower()][0]; print(nli.config.id2label)
P=sorted({(q,j) for s in S.values() for q,l in enumerate(s) for j in l}); gold=[(q,d) for q,x in enumerate(claims) for d in x['cited_doc_ids']]; gi={('s'+str(d)):i for i,d in enumerate([int(z[1:]) for z in ids[:len(XS)]])}
P=sorted(set(P)|{(q,gi['s'+str(d)]) for q,d in gold}); print('pairs',len(P),flush=True); T={j:text(j) for _,j in P}; P.sort(key=lambda z:len(T[z[1]])); pr={}; s=time.time()
with torch.no_grad():
    for a in range(0,len(P),16):
        B=P[a:a+16]; e=tk([T[j] for _,j in B],[claims[q]['claim'] for q,_ in B],truncation=True,max_length=512,padding=True,return_tensors='pt'); z=torch.softmax(nli(**e).logits.float(),-1).numpy()
        for x,p in zip(B,z): pr[x]=round(float(p[ent]),4)
        if a%1600==0:
            z32=torch.softmax(ref32(**e).logits,-1).numpy(); print('bf16 vs fp32: max diff',abs(z-z32).max(),'label changes',int(((z[:,ent]>=.5)!=(z32[:,ent]>=.5)).sum()),flush=True)
        if a%320==0: print(a,round(time.time()-s),flush=True)
lex=LexicalOverlapGrounding(0.6); G={'nli':lambda q,j:pr[(q,j)]>=.5,'lexical':lambda q,j:lex.is_grounded(claims[q]['claim'],[T[j]])}
out={'n_claims':len(claims),'corpus':len(X),'sd':[],'human':{}}; g=np.random.default_rng(0); I=g.integers(0,len(claims),(5000,len(claims)))
for gn,f in G.items():
    v={k:np.array([any(f(q,j) for j in l) for q,l in enumerate(s)]) for k,s in S.items()}; out.setdefault('grounded_share',{})[gn]={k:float(x.mean()) for k,x in v.items()}
    for fam in ('hnsw efS=64','hnsw efS=256','ivfpq m=128 np=8'):
        for lab,pairs in (('exact vs build',[('exact',f'{fam} b{b}') for b in (1,2,3)]),('build vs build',[(f'{fam} b{a}',f'{fam} b{b}') for a,b in ((1,2),(1,3),(2,3))])):
            fl=np.mean([v[a]!=v[b] for a,b in pairs],0); lost=np.mean([(v[a]&~v[b]).mean() for a,b in pairs]); gain=np.mean([(~v[a]&v[b]).mean() for a,b in pairs]); esf=np.mean([len(set(S[a][q])&set(S[b][q]))/K for a,b in pairs for q in range(len(claims))]); chg=np.mean([set(S[a][q])!=set(S[b][q]) for a,b in pairs for q in range(len(claims))])
            d=dict(grader=gn,config=fam,comparison=lab,sd=float(fl.mean()),ci=np.percentile(fl[I].mean(1),[2.5,97.5]).tolist(),lost=float(lost),gained=float(gain),overlap=float(esf),sets_changed=float(chg)); out['sd'].append(d); print(d,flush=True)
# human evidence reached
he=[(q,{gi['s'+str(x)] for x in map(int,claims[q]['evidence'].keys())}) for q in range(len(claims)) if claims[q]['evidence']]; out['human_evidence']={'claims':len(he),**{k:float(np.mean([bool(set(s[q])&h) for q,h in he])) for k,s in S.items()}}
for fam in ('hnsw efS=64','hnsw efS=256','ivfpq m=128 np=8'): out['human_evidence']['flip '+fam]=float(np.mean([bool(set(S['exact'][q])&h)!=bool(set(S[f'{fam} b{b}'][q])&h) for q,h in he for b in (1,2,3)]))
def kap(a,b): a,b=np.array(a),np.array(b); po=(a==b).mean(); pe=a.mean()*b.mean()+(1-a.mean())*(1-b.mean()); return float((po-pe)/(1-pe))
hum=[];N=[];L=[]
for q,d in gold: 
    e=claims[q]['evidence'].get(str(d)); hum.append(bool(e) and e[0]['label']=='SUPPORT'); j=gi['s'+str(d)]; N.append(G['nli'](q,j)); L.append(G['lexical'](q,j))
for n,p in (('nli',N),('lexical',L)):
    h=np.array(hum);p=np.array(p); bs=[kap(h[k],p[k]) for k in g.integers(0,len(h),(2000,len(h)))]; out['human'][n]=dict(pairs=len(h),human_support=int(h.sum()),accuracy=float((h==p).mean()),kappa=kap(h,p),kappa_ci=np.percentile(bs,[2.5,97.5]).tolist(),precision=float((h&p).sum()/max(1,p.sum())),recall=float((h&p).sum()/h.sum()))
out['human']['nli_vs_lexical_kappa']=kap(N,L); print(json.dumps(out['human'],indent=1),json.dumps(out['human_evidence'])); json.dump(out,open('results/revision/e9.json','w'),indent=1); print('E9DONE')
