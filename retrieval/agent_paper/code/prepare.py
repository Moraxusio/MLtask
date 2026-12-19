"""Create four global time blocks. Include terminal requests in the serving stream."""
from pathlib import Path
import csv, hashlib, sys, zipfile, io, os, json
import numpy as np
import polars as pl
ROOT=Path(__file__).resolve().parents[2]
WORK=ROOT/'private/agent'
CUTS={'mooc':['2018-12-01T11:08:59','2019-02-26T23:59:06','2019-04-13T09:46:39','2020-04-08T23:16:04'],
      'junyi':['2019-04-09T11:00:00','2019-05-05T16:30:00','2019-05-30T08:30:00','2019-07-31T21:15:00']}
def hashed(s):
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8],'big')

def ednet(repeat):
    rows=[]
    with zipfile.ZipFile(WORK/'ednet.zip') as z:
        for name in z.namelist():
            p=Path(name)
            if not (p.suffix=='.csv' and p.stem.startswith('u') and p.stem[1:].isdigit()): continue
            if hashed(p.stem)%200!=int(repeat): continue
            with z.open(name) as f:
                for r in csv.DictReader(io.TextIOWrapper(f, encoding='utf-8-sig')):
                    rows.append((p.stem,r['question_id'],int(r['timestamp'])))
    assert len(rows)>50000
    d=pl.DataFrame(rows,schema=['u','i','t'],orient='row')
    # All questions at the same recorded millisecond travel together.
    return d.group_by('u','i').agg(pl.col('t').min()).sort('u','t','i')

def prepare(ds):
    repeat=ds.endswith('2')
    name=ds.rstrip('2')
    if name=='ednet':
        df=ednet(repeat)
        times=np.unique(df['t'].to_numpy())
        cuts=times[(len(times)*np.array([.70,.775,.85,1])).astype(int)-1]
        if repeat: cuts=np.load(WORK/'data/ednet.npz')['cuts']
        df=df.filter(pl.col("t")<=int(cuts[3]))
    else:
        start=30 if repeat else 20
        d=pl.read_parquet(ROOT/f'data/{name}.parquet')
        users=[s for s in d['u'].unique() if start<=hashed(s)%100<start+10]
        cuts=np.array(CUTS[name],dtype='datetime64[s]').astype('int64')
        df=d.filter(pl.col('u').is_in(users)&(pl.col('t')<=int(cuts[3]))).sort('u','t','i')
    vocab=sorted(df.filter(pl.col('t')<=int(cuts[0]))['i'].unique())
    C=len(vocab)
    names=vocab+sorted(set(df['i'])-set(vocab))
    code={v:i for i,v in enumerate(names)}
    items=np.fromiter(map(code.get,df['i']),dtype=np.int32)
    tm=df['t'].to_numpy()
    _,idx=np.unique(df['u'].to_numpy(),return_inverse=True)
    off=np.r_[0,np.flatnonzero((idx[1:]!=idx[:-1])|(tm[1:]!=tm[:-1]))+1,len(tm)].astype('i')
    u=idx[off[:-1]].astype('i')
    t=tm[off[:-1]]
    pop=np.bincount(items[tm<=cuts[0]],minlength=C)
    sp=np.searchsorted(cuts,t).astype('i')
    assert sp.min()==0 and sp.max()==3
    active=np.r_[(u[1:]==u[:-1]) & (sp[1:]==sp[:-1]),False]
    q=np.flatnonzero((sp>0)|active)
    q=q[np.argsort(t[q],kind='stable')].astype('i')
    assert np.all((u[1:]!=u[:-1])|(t[1:]>t[:-1]))
    assert np.bincount(idx).max()+100<C
    np.savez(WORK/f'data/{ds}.npz',items=items,u=u,t=t,split=sp,off=off,pop=pop,q=q,active=active,cuts=cuts)
    print(ds,'catalog',C, 'baskets',np.bincount(sp),'max size',np.diff(off).max(),'cutoffs',cuts,flush=True)
if __name__=='__main__':
    for folder in ('data','private','results'):
        (WORK/folder).mkdir(parents=True,exist_ok=True)
    for ds in sys.argv[1:]: prepare(ds)
