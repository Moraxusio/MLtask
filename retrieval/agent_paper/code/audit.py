"""Additional mechanisms after the main contrasts. No policy, price or seed is reselected."""
import csv,sys
from evaluate import *
from policy import pred
def integral(d,f,h,cap=.04):
    # Average over a uniform second price, with the initial action held fixed.
    a,b=np.clip(f,0,cap),np.clip(h,0,cap)
    diff=(a-b)*(d-(a+b)/2)/cap
    np.testing.assert_allclose(diff,((d-b)**2-(d-a)**2)/(2*cap),atol=1e-14)
    return diff

def top_fraction(v,k):
    """Select k in expectation, averaging exactly across ties."""
    assert 0<=k<=len(v)
    if k==0:return np.zeros_like(v)
    t=np.partition(v,len(v)-k)[len(v)-k]
    return (v>t)+(v==t)*((k-(v>t).sum())/(v==t).sum())

def run_audit(ds,seed):
    d,m=session(ds,seed)
    q=query(d)
    sp=d['split'][q]
    a=sp==2
    t=sp==3
    users=d['u'][q[t]]
    y=matrix(dict(np.load(WORK/f'{ds}-{seed}.npz')),'y')
    policy=Agent(subset(m,a),d['u'][q[a]],y[:a.sum()])
    policy.plan(MAIN)
    y=y[a.sum():]
    mt=subset(m,t)
    actions,_,_=policy.replay(mt)
    saved=dict(np.load(WORK/f'trace-{ds}-{seed}.npz'))
    for k in actions: np.testing.assert_array_equal(saved[k],actions[k])
    ix=np.arange(len(users))
    root=actions['Stop']
    x=state(mt,0)
    c=MAIN[0]
    tab=defaultdict(list)
    def log(table,**kw):
        tab[table].append(dict(dataset=ds,seed=seed,**kw))
    # Each row represents a fixed root, or one of the two forced-first regimes.
    v={}
    for b in [1,2]:
        f=pred(policy.cont[b],state(mt,b))
        h=pred(policy.blind[b],x)
        backup=pred(policy.gain[3-b],x)
        v[b]=np.stack([y[:,3]-y[:,b],f,h,y[:,3-b]-y[:,0],backup])
    for tag in ('policy','L','S'):
        rt=root if tag=='policy' else np.full(len(root),1 if tag=='L' else 2)
        g,f,h,e,w=np.where(rt==1,v[1],np.where(rt==2,v[2],0))
        unblind=(f>c).astype(float)
        blind=(h>c).astype(float)
        if tag=='policy':
            assert np.array_equal(unblind,actions['Agent']==3)
            assert np.array_equal(blind,actions['Blind']==3)
        control=np.zeros(len(rt))
        for b in (1,2):
            msk=rt==b
            k=int(unblind[msk].sum())
            control[msk]=top_fraction(h[msk],k)
            assert np.isclose(control[msk].sum(),k)
        comparisons=dict(unblind=(unblind-blind)*(g-c),quota=(unblind-control)*g,area=integral(g,f,h),
                         area01=integral(g,f,h,.01))
        if tag=='policy':
            for p in (.01,.05,.10,.25,.50):
                mix=(1-p)*h+p*w
                # One hypothetical independent failure of the first call. No synthetic labels.
                comparisons[f'status{p}']=(1-p)*integral(g,h,mix)+p*integral(e,w,mix)
                comparisons[f'point{p}']=(1-p)*((h>c).astype(float)-(mix>c))*(g-c)+p*((w>c).astype(float)-(mix>c))*(e-c)
        cis,macro=bootstrap(np.stack(list(comparisons.values()),axis=1),users,family=3)
        for j,(kind,delta) in enumerate(comparisons.items()):
            log('audit',first=tag,contrast=kind,gain=delta.mean(),lo=cis[j,0],hi=cis[j,1],lo3=cis[j,2],hi3=cis[j,3],
                 user_mean=macro[j],changed=int(np.sum(unblind!=blind)),n=len(rt))
        if seed==1729:
            for price in np.linspace(0,.04,161):
                log('curves',first=tag,price=price,difference=np.mean(((f>price).astype(float)-(h>price))*(g-price)),
                    response_calls=np.mean(f>price),blind_calls=np.mean(h>price))
    for name,rows in tab.items():
        with (WORK/f'{name}_{ds}-{seed}.csv').open('w') as out:
            writer=csv.DictWriter(out,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
if __name__=='__main__':
    for arg in sys.argv[1:]:
        ds,seed=arg.split(':')
        run_audit(ds,int(seed))
