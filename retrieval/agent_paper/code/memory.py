"""Replay state at every request. An equal-time batch becomes shared evidence only after all reads."""
from collections import Counter,defaultdict
from itertools import groupby
from pathlib import Path
import numpy as np, sys
from prepare import WORK
K=30
def read(ds):
    return dict(np.load(WORK/f'data/{ds}.npz'))
def query(d):
    q=d['q']
    return q[d['split'][q]>0]

def replay(d,ds):
    pop=d['pop']
    C=len(pop)
    order=np.argsort(-pop,kind='stable').tolist()
    pop=pop.tolist()
    it=d['items'].tolist()
    X=[tuple(it[l:r]) for l,r in zip(d['off'],d['off'][1:])]
    U,T,P=[d[k].tolist() for k in ('u','t','split')]
    unit=1000 if ds.startswith('ednet') else 1
    H,L=defaultdict(Counter),defaultdict(Counter)
    last=defaultdict(dict)
    seen=defaultdict(set)
    total=Counter()
    recent=Counter()
    for j,x in enumerate(X):
        if P[j]: continue
        seen[U[j]].update(x)
        if j and U[j]==U[j-1]:
            for a in X[j-1]:
                H[a].update(x)
                total[a]+=len(x)
    def scores(x,past,h,sums):
        mass={}
        for a in x:
            if sums[a]:
                for i,count in h[a].items():
                    if i not in past:
                        mass[i]=mass.get(i,0.)+count/sums[a]/len(x)
        return mass
    def sort(m):
        return sorted(m,key=lambda i:(-m[i],-pop[i] if i<C else 0,i))[:K]
    def pad(idx,past):
        if len(idx)<K:
            skip=set(idx)
            for i in order:
                if i not in past and i not in skip:
                    idx.append(i)
                    if len(idx)==K: break
        return idx
    q=query(d)
    n=len(q)
    y={k:np.full((n,K),-1,dtype='i') for k in ('h','l','pool')}
    y.update({k:np.zeros((n,K),dtype='f') for k in ('hm','lm','age')})
    y['x']=np.zeros((n,10),dtype='f')
    y['extra']=np.zeros((n,3),dtype='f')
    z=0
    for t,batch in groupby(q.tolist(),key=T.__getitem__):
        js=list(batch)
        for j in js:
            u=U[j]
            past=seen[u]
            x=X[j]
            past.update(x)
            h=scores(x,past,H,total)
            l=scores(x,past,L,recent)
            pool={}
            for a in x:
                denom=total[a]+recent[a]
                if not denom: continue
                for side in [H,L]:
                    for i,v in side[a].items():
                        if i not in past:
                            pool[i]=pool.get(i,0.)+v/denom/len(x)
            hs=pad(sort(h),past)
            ls=sort(l)
            y['h'][z]=hs
            y['hm'][z]=[h.get(i,0) for i in hs]
            y['pool'][z]=pad(sort(pool),past)
            y['l'][z,:len(ls)]=ls
            y['lm'][z,:len(ls)]=[l[i] for i in ls]
            for r,i in enumerate(ls):
                delta=t-max(last[a].get(i,-1) for a in x)
                assert 0<delta<=t
                y['age'][z,r]=np.log1p(delta/unit)
            y['x'][z]=[len(past),len(x),sum(a>=C for a in x)/len(x),
                (t-T[j-1])/unit if j and U[j-1]==u else -1,
                sum(total[a] for a in x),len(h),sum(h.values()),
                y['hm'][z,0],y['hm'][z,1],y['hm'][z,9]]
            y['extra'][z]=[sum(recent[a] for a in x),len(l),sum(l.values())]
            z+=1
        for j in js:
            if j and U[j]==U[j-1]:
                for a in X[j-1]:
                    L[a].update(X[j])
                    recent[a]+=len(X[j])
                    last[a].update(dict.fromkeys(X[j],t))
    assert z==len(q)
    return y
if __name__=='__main__':
    for ds in sys.argv[1:]:
        data=replay(read(ds),ds)
        np.savez(WORK/f'{ds}.npz',**data)
        print(ds,'memory ready',flush=True)
