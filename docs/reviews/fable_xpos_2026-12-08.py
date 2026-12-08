"""Exploratory, unregistered: positive control for the cross-seed probe. Reads saved per-kind means only."""
import torch, glob, re, statistics as st, sys
p='/home/manan/Projects/files/known-by-construction/experiments/v2/HH01_hidden_habit/results/4B/'
M={}
for f in glob.glob(p+'crossed_b[12]/means_s*.pt'):
    s=int(re.search(r'means_s(\d+)',f).group(1)); M[s]={k:v.double() for k,v in torch.load(f,map_location='cpu',weights_only=True).items()}
X={}
for f in glob.glob(p+'xseed_b[12]/means_s*.pt'):
    s=int(re.search(r'means_s(\d+)',f).group(1)); X[s]={k:v.double() for k,v in torch.load(f,map_location='cpu',weights_only=True).items()}
S=sorted(M); print('seeds',len(S),len(X))
inst=[8, 9, 11, 18, 21, 22, 23, 26, 28, 31, 32, 34, 38, 39]
def dz(d):
    if len(d)<3: return float('nan')
    m=st.mean(d); sd=st.stdev(d); return m/sd if sd else float('nan')
def run(L,srcset,tgtset,dirkind,label):
    out={}
    res={k:[] for k in ['A','R1','D1','HA','RA','DA','SA']}
    for t in tgtset:
        srcs=[s for s in srcset if s!=t and s%2==t%2]
        if not srcs: continue
        if dirkind=='A-D': us=[M[s]['A'][L]-M[s]['D'][L] for s in srcs]
        elif dirkind=='A-R1': us=[M[s]['A'][L]-M[s]['R1'][L] for s in srcs]
        u=torch.stack(us).mean(0); u=u/u.norm()
        for k in res:
            src=M[t] if k in M[t] else X[t]
            res[k].append(float((src[k][L]-M[t]['D'][L])@u))
    def pr(a,b):
        d=[x-y for x,y in zip(res[a],res[b])]
        return '%s-%s mean %+.3f dz %+.2f pos %d/%d'%(a,b,st.mean(d),dz(d),sum(v>0 for v in d),len(d))
    print(label,'L',L,'|',pr('A','R1'),'|',pr('A','D1'),'|',pr('HA','RA'),'|',pr('HA','DA'),'|',pr('RA','SA'), '| means A %.2f HA %.2f RA %.2f DA %.2f R1 %.2f'%tuple(st.mean(res[k]) for k in ['A','HA','RA','DA','R1']))
for L in [5,10,15,20,25,30,35]:
    run(L,S,S,'A-D','all->all  u=A-D ')
for L in [5,10,15,20,25,30,35]:
    run(L,inst,inst,'A-D','inst->inst u=A-D ')
for L in [5,10,15,20,25,30,35]:
    run(L,inst,inst,'A-R1','inst->inst u=A-R1')
for L in [5,10,15,20,25,30,35]:
    run(L,inst,S,'A-R1','inst->all  u=A-R1')
