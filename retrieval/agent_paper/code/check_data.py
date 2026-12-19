"""Private checks on all histories, independent scores and prefix invariance. No raw data exported."""
from audit import *
from memory import replay
from collect import SETS

def tiny():
    # Users 0 and 1 both reach 1 at t=3. User 2 also queries 0 at t=3.
    # User 3 sees their two completed edges a tick later. No train->post boundary is skipped.
    d=dict(pop=np.ones(45,dtype='i'),items=np.array([0,1,0,1,0,0,2]),off=np.arange(8),
        t=np.array([1,3,2,3,3,4,5]),u=np.array([0,0,1,1,2,3,3]),split=np.array([0,1,1,1,1,1,1]),q=np.array([2,1,3,4,5,6]))
    a=replay(d,'test')
    assert (a['l'][3]==-1).all() and a['l'][4,0]==1 and a['extra'][4,0]==2
    d['items'][-1]=11
    b=replay(d,'test')
    for k in a:np.testing.assert_array_equal(a[k][:-1],b[k][:-1])
    # Numerical check of exact area against direct integration by intervals.
    for g,f,h in ((.7,.13,-.1),(-.3,.02,.008),(.05,0,.04)):
        pts=sorted(set(np.clip([0,f,h,.04],0,.04)))
        total=0.
        for l,r in zip(pts,pts[1:]):
            c=(l+r)/2
            total+=(r-l)*(int(f>c)-int(h>c))*(g-c)
        assert abs(total/.04-integral(g,f,h))<1e-12
    np.testing.assert_allclose(top_fraction(np.array([4.,4.,1.]),1),[.5,.5,0])
    print('Synthetic tests passed')

def check(ds,seed):
    d,m=session(ds,seed)
    q=query(d)
    sp=d['split'][q]
    t=sp==3
    assert np.all(np.diff(d['t'][q])>=0) and np.all(sp<=3)
    seen=defaultdict(set)
    # Users are grouped, so use the contiguous prefix within a user.
    items=d['items'].tolist()
    top=dict(np.load(WORK/f'{ds}-{seed}.npz'))
    route=dict(np.load(WORK/f'trace-{ds}-{seed}.npz'))
    C=len(d['pop'])
    assert m['s'].max()<C and m['h'].max()<C
    assert (m['lm']>0).all()==(m['l']>=0).all()
    assert np.array_equal(m['lm']>0,m['l']>=0) and np.all(m['age'][m['l']>=0]>0)
    assert np.all(np.diff(m['hm'],axis=1)<=1e-6)
    assert np.all(np.diff(m['lm'],axis=1)<=1e-6)
    assert np.all(top['closed']<C)
    assert np.array_equal(top['yclosed']==0,(top['rclosed']==0))
    assert np.array_equal(route['Agent']==3,(route['margin']>0))
    # Unpaid tools are not required even as inputs for the feature builders.
    short=np.arange(30)
    for b in range(4):
        allowed=['x','h','hm']+(['s'] if b&2 else [])+(['l','extra','age','lm'] if b&1 else [])
        local={k:m[k] for k in allowed}
        pop=np.ones(max(items)+1)
        for left,right in zip(union(local,short,b,pop),union(m,short,b,pop)):
            np.testing.assert_array_equal(left,right)
        if b!=3:
            np.testing.assert_array_equal(state(local,b),state(m,b))
    if seed==1729:
        tm=d['t']
        z=np.argsort(tm,kind='stable')
        if ds.endswith('2'):
            assert np.array_equal(d['cuts'],read(ds[:-1])['cuts'])
        first=np.full(max(items)+1,tm.max()+1,dtype='int64')
        np.minimum.at(first,d['items'],np.repeat(tm,np.diff(d['off'])))
        assert np.all(first[m['l']][m['l']>=0]<np.broadcast_to(tm[q,None],m['l'].shape)[m['l']>=0])
        assert np.all(first[C:]>d['cuts'][0])
    where=np.searchsorted(d['u'],d['u'][q])
    offs=d['off']
    # Check every post-training candidate against all past items.
    for j,h,lists in zip(q,where,np.hstack([m['h'],m['s'],m['l'],m['pool']]).tolist()):
        assert set(items[offs[h]:offs[j+1]]).isdisjoint(lists)
    # Independent scalar computation of the two deployed policies, including last requests.
    offset=np.sum(sp==2)
    for j,ref in enumerate(q[t]):
        y=set(items[offs[ref+1]:offs[ref+2]]) if d['active'][ref] else set()
        for key in ('Agent','Commit','Both'):
            b=str(route[key][j])
            k=offset+j
            ids=top[b][k].tolist()
            dcg=sum(v for v,i in zip(DIS,ids) if i in y)
            ndcg=dcg/sum(DIS[:len(y)]) if y else 0
            assert abs(top['y'+b][k]-ndcg)<1e-12
            assert abs(top['r'+b][k]-len(y.intersection(ids))/max(len(y),1))<1e-12
    print(ds,seed,len(q),'candidate histories and',t.sum(),'test rows checked',flush=True)
if __name__=='__main__':
    tiny()
    for ds in sys.argv[1:] or SETS+[x+'2' for x in SETS]:
        for seed in ([1729] if ds.endswith('2') else [1729,2027,4099]):check(ds,seed)
