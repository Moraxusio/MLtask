"""Build four action outcomes for offline supervision. Keep oracle targets outside feature code."""
import sys,os
from pathlib import Path
import numpy as np
from memory import K,WORK,read,query
sys.path.insert(0,str(WORK/'lib'))
import lightgbm as lgb
DIS=1/np.log2(np.arange(2,12))
IDCG=np.r_[1.,np.cumsum(DIS)]
PARAMS=dict(objective='regression',num_threads=4,verbosity=-1,deterministic=True,
    force_col_wise=True,learning_rate=.08,num_leaves=15,min_data_in_leaf=100,lambda_l2=5.)
def fit(x,y,n=80,**kw):
    return lgb.train(dict(PARAMS,**kw),lgb.Dataset(x,label=y),num_boost_round=n)
def session(ds,seed):
    d=read(ds)
    m=dict(np.load(WORK/f'{ds}.npz'))
    m['s']=np.load(WORK/f'private/{ds}_align_{seed}.npy')[:,:K]
    assert len(m['s'])==len(query(d))
    return d,m
def targets(d,q):
    active=d['active'][q]
    n=np.zeros(len(q),dtype='i')
    n[active]=np.diff(d['off'])[q[active]+1]
    r,pos=np.where(np.arange(n.max())<n[:,None])
    i=d['items'][d['off'][q[r]+1]+pos]
    return n,r,i
def keys(r,i):
    return (r.astype('int64')<<32)+i
def outcomes(d,q,top):
    n,r,i=targets(d,q)
    hit=np.isin(keys(np.arange(len(q))[:,None],top[:,:10]),keys(r,i))
    y=(hit*DIS).sum(1)/IDCG[np.minimum(n,10)]
    rec=hit.sum(1)/np.maximum(n,1)
    return y,rec
def state(m,b):
    # No model scores or graph statistics from an unrequested service.
    x=m['x']
    if b==0: return x
    a=m['l' if b==1 else 's']
    h=m['h']
    idx=np.arange(len(x))[:,None]
    overlap=np.isin(keys(idx,a),keys(idx,h))
    add=[a[:,0]==h[:,0],overlap[:,:5].sum(1),overlap.sum(1)]
    if b==1:
        add.extend([*m['extra'].T,m['lm'][:,0],m['lm'][:,1],m['age'][:,0]])
    return np.column_stack([x,*add]).astype('f')
def union(m,ix,b,pop):
    sources=['h']+(['l'] if b&1 else [])+(['s'] if b&2 else [])
    stack=np.hstack([m[a][ix] for a in sources])
    r,col=np.where(stack>=0)
    ids=stack[r,col]
    name,inv=np.unique(keys(r,ids),return_inverse=True)
    row=(name>>32).astype('i')
    ids=(name%(2**32)).astype('i')
    ranks=np.zeros((len(row),3),dtype='i')
    for j,a in enumerate(sources):
        use=col//K==j
        ranks[inv[use],'hls'.index(a)]=1+col[use]%K
    x=[pop[ids],*m['x'][ix[row]].T]
    for a in sources:
        rank=ranks[:,'hls'.index(a)]
        x.append(rank)
        if a!='s':
            for key in ([a+'m','age'] if a=='l' else ['hm']):
                x.append(np.where(rank,m[key][ix[row],rank-1],0))
    if b&1:
        x.extend(m['extra'][ix[row]].T)
    return row,ids,ranks,np.stack(x,axis=1).astype('f')

def top(row,ids,s,n):
    # Score descending, canonical item ID ascending on ties.
    order=np.lexsort((ids,-s,row))
    counts=np.bincount(row,minlength=n)
    assert counts.min()>=10
    select=(np.cumsum(counts)-counts)[:,None]+np.arange(10)
    return ids[order[select]]

def run(ds,seed):
    d,m=session(ds,seed)
    q=query(d)
    sp=d['split'][q]
    n,r,i=targets(d,q)
    hit=keys(r,i)
    pop=np.zeros(d['items'].max()+1,dtype='f')
    C=len(d['pop'])
    pop[:C]=d['pop']
    fit_ix=np.flatnonzero((sp==1)&(n>0))
    test=np.flatnonzero(sp>=2)
    out={}
    for name in ['h','s','pool']:
        out[name]=m[name][test,:10]
    fs,ps=targets(d,q[fit_ix])[1:]
    for b in range(4):
        row,ids,_,x=union(m,fit_ix,b,pop)
        y=np.isin(keys(row,ids),keys(fs,ps))/IDCG[np.minimum(n[fit_ix][row],10)]
        model=fit(x,y)
        del x,y,row,ids
        model.save_model(str(WORK/f'{ds}-{seed}-{b}.txt'))
        order={}
        for start in range(0,len(test),5000):
            ix=test[start:start+5000]
            row,ids,ranks,x=union(m,ix,b,pop)
            scores=model.predict(x,num_threads=4)
            def add(name,score):
                order.setdefault(name,[]).append(top(row,ids,score,len(ix)))
            add(str(b),scores)
            if b==3:
                add('closed',np.where(ids<C,scores,-np.inf))
                h,l,s=ranks.T
                fill=(h>0)&(m['hm'][ix[row],h-1]==0)
                add('rrf',((ranks>0)/(60.+ranks)).sum(1))
                add('nofill',((ranks>0)/(60.+ranks)).sum(1)-fill/(60.+h))
                add('short',((ranks>0)/(10.+ranks)).sum(1)-fill/(10.+h))
                # Ideal discounted score with any permutation of the acquired candidates.
                good=np.isin(keys(ix[row],ids),hit)
                add('ideal',good.astype(float))
            if b==2:
                add('idealhs',np.isin(keys(ix[row],ids),hit).astype(float))
        out.update({name:np.vstack(p) for name,p in order.items()})
        print(ds,seed,b,'ready',flush=True)
    for k,v in list(out.items()):
        assert v.min()>=0 and not (np.diff(np.sort(v,axis=1))==0).any()
        out['y'+k],out['r'+k]=outcomes(d,q[test],v)
    np.savez(WORK/f'{ds}-{seed}.npz',**out)
if __name__=='__main__':
    for arg in sys.argv[1:]:
        ds,seed=arg.split(':')
        run(ds,int(seed))
