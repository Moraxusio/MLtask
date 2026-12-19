"""Aggregate all fixed-log contrasts. No identifiers or per-request outputs are exported."""
from collections import defaultdict
import csv,sys
from rank import *
from policy import Agent,MAIN,PRICES,subset
TABLES=Path(__file__).resolve().parents[1]/'tables'
def bootstrap(values,groups,family=6):
    _,inv,size=np.unique(groups,return_inverse=True,return_counts=True)
    sums=np.stack([np.bincount(inv,weights=v) for v in values.T],axis=1)
    rng=np.random.default_rng(1729)
    draws=[]
    for _ in range(50):
        ix=rng.integers(len(size),size=(100,len(size)))
        draws.append(sums[ix].sum(1)/size[ix].sum(1)[:,None])
    return np.quantile(np.vstack(draws),[.025,.975,.025/family,1-.025/family],axis=0).T,(sums/size[:,None]).mean(0)
def matrix(out,k):
    return np.column_stack([out[k+str(j)] for j in range(4)])
def run(ds,seed):
    d,m=session(ds,seed)
    q=query(d)
    sp=d['split'][q]
    out=dict(np.load(WORK/f'{ds}-{seed}.npz'))
    train=sp==2
    test=sp==3
    qt=q[test]
    C=len(d['pop'])
    n,r,i=targets(d,qt)
    ok=n>0
    u=d['u'][qt]
    day=d['t'][qt]//(86400000 if ds.startswith('ednet') else 86400)
    y=matrix(out,'y')
    rec=matrix(out,'r')[train.sum():]
    policy=Agent(subset(m,train),d['u'][q[train]],y[:train.sum()])
    y=y[train.sum():]
    test_m=subset(m,test)
    tab=defaultdict(list)
    def log(name,**kwargs):
        tab[name].append(dict(dataset=ds,seed=seed,**kwargs))
    def get(k):return out[k][train.sum():]
    if seed==1729:
        log('datasets',users=len(set(d['u'])),items=len(set(d['items'])),catalog=C,contacts=len(d['items']),
            **{f't{j}':v for j,v in enumerate(d['cuts'])},
            **{f'b{j}':np.sum(d['split']==j) for j in range(4)},
            **{f'a{j}':np.sum((d['split']==j)&d['active']) for j in range(4)},
            requests=len(qt),resolved=ok.sum(),test_users=len(set(u)),resolved_users=len(set(u[ok])),
            days=len(set(day)),mean_basket=n[ok].mean(),cold_items=np.mean(i>=C),
            cold_query=np.isin(np.arange(len(qt)),r[i>=C]).sum()/ok.sum())
    for name in ('h','s','pool','rrf','nofill','short','closed','ideal','idealhs','0','1','2','3'):
        log('rankings',method=name,ndcg=get('y'+name)[ok].mean(),recall=get('r'+name)[ok].mean())
    for prices in (PRICES if seed==1729 else [MAIN]):
        policy.plan(prices)
        actions,value,margin=policy.replay(test_m)
        cost=policy.cost
        idx=np.arange(len(u))
        oracle=(y-cost).argmax(1)
        actions['Oracle']=oracle
        util={}
        def report(name,nd,rr,l,s):
            calls=l.astype(float)+s
            util[name]=nd-prices[0]*l-prices[1]*s
            assert not nd[~ok].any()
            log('policies',price_L=prices[0],price_S=prices[1],method=name,
                ndcg=nd[ok].mean(),recall=rr[ok].mean(),reward=nd.mean(),utility=util[name].mean(),
                calls=calls.mean(),L=l.mean(),S=s.mean(),resolved_calls=calls[ok].mean(),
                unresolved_calls=calls[~ok].mean(),unresolved_share=calls[~ok].sum()/max(calls.sum(),1),
                resolved_utility=util[name][ok].mean(),macro_utility=np.mean(np.bincount(u,weights=util[name])[np.unique(u)]/np.bincount(u)[np.unique(u)]))
        for name,a in actions.items():
            report(name,y[idx,a],rec[idx,a],a&1,(a&2)//2)
        a,root=actions['Agent'],actions['Stop']
        p=np.zeros(len(a))
        for b in (1,2):
            sel=root==b
            if sel.any():p[sel]=np.mean(a[sel]==3)
        report('Matched',(1-p)*y[idx,root]+p*y[:,3],(1-p)*rec[idx,root]+p*rec[:,3],
               (root==1)+p*(root==2),(root==2)+p*(root==1))
        assert np.isclose((util['Agent']-util['Matched']).mean(),(((a==3)-p)*(y[:,3]-y[idx,root])).mean())
        if prices!=MAIN:continue
        np.savez(WORK/f'trace-{ds}-{seed}.npz',**actions,margin=margin,value=value)
        contrasts={( 'Agent',k):util['Agent']-util[k] for k in
               ['Both','Commit','Fixed','L','S','Greedy','Blind','Matched','Stop','LiveFirst','SeqFirst','H']}
        for key,base in [('3','closed'),('3','pool'),('3','short'),('3','2'),('3','1'),('nofill','rrf')]:
            contrasts[key,base]=get('y'+key)-get('y'+base)
        values=np.stack(list(contrasts.values()),axis=1)
        ci,macro=bootstrap(values,u)
        time_ci,_=bootstrap(values,day)
        for j,(k,base) in enumerate(contrasts):
            v=values[:,j]
            log('contrasts',method=k,base=base,metric='utility' if k=='Agent' else 'reward',delta=v.mean(),
                lo95=ci[j,0],hi95=ci[j,1],lo_adj=ci[j,2],hi_adj=ci[j,3],macro=macro[j],
                day_lo=time_ci[j,0],day_hi=time_ci[j,1],wins=np.sum(v>1e-12),losses=np.sum(v< -1e-12))
        if seed!=1729:continue
        for b in (0,1,2):
            sel=root==b
            go=a==3
            D=y[:,3]-y[:,b]
            def avg(arr,use): return arr[use].mean() if use.any() else ''
            log('routes',first=b,n=sel.sum(),second=(go&sel).sum(),gain_called=avg(D,sel&go),
                gain_skipped=avg(D,sel&~go),vs_matched=np.mean(sel*(go-p)*D),
                vs_stop=np.mean(sel*(util['Agent']-util['Stop'])),vs_blind=np.mean(sel*(util['Agent']-util['Blind'])))
        cold=np.isin(idx,r[i>=C])
        for what,sel in [('cold',cold),('warm',ok&~cold),('terminal',~ok),('no_edge',test_m['x'][:,5]==0),('edge',test_m['x'][:,5]>0)]:
            nd=y[idx,a]
            def conditional(v):return v[sel&ok].mean() if (sel&ok).any() else ''
            log('strata',group=what,n=sel.sum(),agent=conditional(nd),both=conditional(y[:,3]),
                closed=conditional(get('yclosed')),live=np.mean((a[sel]&1)>0),seq=np.mean((a[sel]&2)>0),
                contribution=np.mean(sel*(y[:,3]-get('yclosed')))/ok.mean(),
                vs_full=np.mean(sel*(util['Agent']-util['Both'])))
        # First resolved L-first example in chronological order, in each outcome class.
        delta=y[:,3]-y[idx,root]
        for what,sel in [('beneficial',(a==3)&(delta>0)),('harmful',(a==3)&(delta<0)),
                         ('missed',(a!=3)&(delta>0)),('saved',(a!=3)&(delta==0))]:
            rows=np.flatnonzero(sel&ok&(root==1))
            if not len(rows):continue
            t=rows[0]
            log('examples',kind=what,history=test_m['x'][t,0],degree=test_m['x'][t,5],live_degree=test_m['extra'][t,1],
                top_live_mass=test_m['lm'][t,0],first_L=value[t,1],first_S=value[t,2],second_margin=margin[t],
                stop=y[t,1],both=y[t,3],choice=a[t])
        print(ds,seed,[(k,round(v.mean(),5)) for k,v in util.items()],flush=True)
    return tab

if __name__=='__main__':
    for arg in sys.argv[1:]:
        ds,seed=arg.split(':')
        tag=f'{ds}-{seed}'
        res=run(ds,int(seed))
        for name,rows in res.items():
            with (WORK/f'{name}_{tag}.csv').open('w') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
