import sys, time, re, numpy as np, pandas as pd
from scipy import sparse
D=sys.argv[1]
# --- parse hp.obo
parents={}; names={}; obsolete=set(); cur=None
for line in open(f'{D}/hp.obo'):
    line=line.strip()
    if line=='[Term]': cur=None; continue
    if line.startswith('id: HP:'): cur=line[4:]; parents[cur]=[]
    elif cur and line.startswith('name: '): names[cur]=line[6:]
    elif cur and line.startswith('is_a: '): parents[cur].append(line[6:16])
    elif cur and line=='is_obsolete: true': obsolete.add(cur)
    elif line.startswith('[Typedef]'): cur=None
live=[t for t in parents if t not in obsolete]
print('live terms',len(live))
anc={}
def ancestors(t):
    if t in anc: return anc[t]
    s={t}
    for p in parents.get(t,[]): s|=ancestors(p)
    anc[t]=s; return s
sys.setrecursionlimit(10000)
PA='HP:0000118'  # phenotypic abnormality
pa_terms=[t for t in live if PA in ancestors(t)]
print('phenotypic abnormality terms',len(pa_terms))
idx={t:i for i,t in enumerate(pa_terms)}
# --- annotations
df=pd.read_csv(f'{D}/phenotype.hpoa',sep='\t',comment='#',low_memory=False)
df=df[(df.aspect=='P')&(df.qualifier.isna())&(df.hpo_id.isin(idx))]
def freq(f):
    if pd.isna(f): return 0.5
    f=str(f)
    m={'HP:0040280':1.0,'HP:0040281':0.895,'HP:0040282':0.545,'HP:0040283':0.17,'HP:0040284':0.025,'HP:0040285':0.0}
    if f in m: return m[f]
    if '/' in f: a,b=f.split('/'); return int(a)/max(int(b),1)
    if f.endswith('%'): return float(f[:-1])/100
    return 0.5
df['f']=df.frequency.map(freq)
dis=sorted(df.database_id.unique()); didx={d:i for i,d in enumerate(dis)}
print('diseases',len(dis))
# closure matrix
rows=[];cols=[]
prof={}
for d,g in df.groupby('database_id'):
    prof[d]=list(zip(g.hpo_id,g.f))
    cl=set()
    for t in g.hpo_id: cl|=ancestors(t)
    for t in cl:
        if t in idx: rows.append(didx[d]); cols.append(idx[t])
C=sparse.csc_matrix((np.ones(len(rows),dtype=np.float32),(rows,cols)),shape=(len(dis),len(pa_terms)))
# IC from closure counts
cnt=np.asarray(C.sum(0)).ravel()+1
IC=-np.log(cnt/ (len(dis)+1)); IC=IC.astype(np.float32)
anc_idx={t:np.array([idx[a] for a in ancestors(t) if a in idx]) for t in pa_terms}
def score(pterms):
    # patient->disease best-match average IC
    S=np.zeros(len(dis),dtype=np.float32)
    for t in pterms:
        a=anc_idx[t]
        M=C[:,a].toarray()*IC[a]
        S+=M.max(1)
    return S/max(len(pterms),1)
rng=np.random.default_rng(0)
def simulate(d):
    terms=[t for t,f in prof[d] if rng.random()<max(f,0.05)]
    if len(terms)<2: terms=[t for t,_ in prof[d]][:2]
    out=[]
    for t in terms:
        r=rng.random()
        if r<0.2 and parents.get(t): p=[x for x in parents[t] if x in idx]; out.append(p[0] if p else t)  # imprecision
        else: out.append(t)
    k=max(1,len(out)//5)
    out+=list(rng.choice(pa_terms,k))  # noise
    return list(dict.fromkeys(out))
test=rng.choice(dis,300,replace=False)
ranks=[];t0=time.time()
for d in test:
    s=score(simulate(d)); r=(s>s[didx[d]]).sum()+1; ranks.append(r)
el=time.time()-t0; ranks=np.array(ranks)
print(f'sec/patient {el/len(test):.3f}')
for k in (1,5,10): print('top',k,(ranks<=k).mean())
import json,glob
fs=glob.glob(f'{D}/pp/**/*.json',recursive=True)
ranks=[];skip=0
for f in fs:
    j=json.load(open(f))
    ds=[x['term']['id'] for x in j.get('diseases',[])]
    if len(ds)!=1 or ds[0] not in didx: skip+=1; continue
    pt=[p['type']['id'] for p in j.get('phenotypicFeatures',[]) if not p.get('excluded') and p['type']['id'] in idx]
    if not pt: skip+=1; continue
    s=score(pt); ranks.append((s>s[didx[ds[0]]]).sum()+1)
ranks=np.array(ranks); print('real cases',len(ranks),'skipped',skip)
for k in (1,5,10): print('real top',k,round((ranks<=k).mean(),3))
print('MRR',round((1/ranks).mean(),3))
# leakage check: drop annotations of the target disease that cite the case's own publication
ref=df.groupby('database_id')
def case_pmids(j):
    return {r['id'] for r in j.get('metaData',{}).get('externalReferences',[]) if r.get('id','').startswith('PMID')}
ranks2=[];affected=0
for f in fs:
    j=json.load(open(f))
    ds=[x['term']['id'] for x in j.get('diseases',[])]
    if len(ds)!=1 or ds[0] not in didx: continue
    pt=[p['type']['id'] for p in j.get('phenotypicFeatures',[]) if not p.get('excluded') and p['type']['id'] in idx]
    if not pt: continue
    d=ds[0]; g=ref.get_group(d); pm=case_pmids(j)
    keep=g[~g.reference.isin(pm)]
    s=score(pt)
    if len(keep)<len(g):
        affected+=1
        cl=set()
        for t in keep.hpo_id: cl|=ancestors(t)
        cl={idx[t] for t in cl if t in idx}
        own=sum(max([IC[a] for a in anc_idx[t] if a in cl],default=0) for t in pt)/len(pt)
        s[didx[d]]=own
    ranks2.append((s>s[didx[d]]).sum()+1)
ranks2=np.array(ranks2); print('cases whose own paper is cited in annotations',affected)
for k in (1,5,10): print('leak-free top',k,round((ranks2<=k).mean(),3))
print('leak-free MRR',round((1/ranks2).mean(),3))
