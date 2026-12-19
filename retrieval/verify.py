"""Validate aggregate accounting, print effect sizes. No ML libraries required."""
from pathlib import Path
from math import isclose
import csv
import sys

def near(a, b):
    assert isclose(float(a), float(b), abs_tol=1e-10), (a, b)

def check(folder):
    tables = {}
    for path in folder.glob('*.csv'):
        with path.open(encoding='utf8') as src:
            tables[path.stem] = list(csv.DictReader(src))
    assert tables.get('datasets')
    def rows(table, **filters):
        return [r for r in tables[table] if r['dataset']==ds and
                all(r[k]==str(v) for k,v in filters.items())]
    def one(name, **kw):
        r, = rows(name, **kw)
        return r
    def primary(method):
        return one('policies', method=method, price_L=.005, price_S=.005, seed=1729)
    print('cohort     requests  saved%    Agent-Both  Agent-Commit  Ridge-Commit  Agent-Blind')
    for d in tables['datasets']:
        ds = d['dataset']
        n, resolved = int(d['requests']), int(d['resolved'])
        near(n-resolved,d['test_users'])
        near(n,d['b3'])
        near(resolved,d['a3'])
        p = resolved/n
        for row in rows('policies'):
            r, u, k, l, s, cl, cs = [float(row[f]) for f in
                ('reward','utility','calls','L','S','price_L','price_S')]
            near(r,p*float(row['ndcg']))
            near(k,l+s)
            near(u,r-cl*l-cs*s)
        def u(method):
            return float(primary(method)['utility'])
        for base in ('Both','Commit','Matched','Blind'):
            near(u('Agent')-u(base),one('contrasts',seed=1729,method='Agent',base=base)['delta'])
        for row in rows('ablation'):
            near(row['utility'],p*float(row['ndcg'])-.005*float(row['calls']))
            near(row['delta'],u('Commit')-float(row['utility']))
        for key in ('utility','ndcg','recall','calls'):
            near(primary('Commit')[key],one('ablation',method='Commit')[key])
        sw = rows('switches')
        assert len(sw)==2
        for row in sw:
            near(row['gain'],float(row['positive'])+float(row['negative']))
        obs = one('audit',seed=1729,first='policy',contrast='unblind')
        near(sum(int(r['changed']) for r in sw),obs['changed'])
        near(sum(float(r['gain']) for r in sw),obs['gain'])
        near(u('Agent')-u('Blind'),obs['gain'])
        near(sum(float(r['contribution']) for r in rows('strata') if r['group'] in ('cold','warm')),
             float(primary('Both')['ndcg'])-float(one('rankings',method='closed',seed=1729)['ndcg']))
        near(sum(int(r['n']) for r in rows('routes')),n)
        assert len(rows('training'))==16
        gain = -float(one('ablation',method='Ridge')['delta'])
        print(f"{ds:9} {n:9,} {100-50*float(primary('Agent')['calls']):7.1f} "
              f"{u('Agent')-u('Both'):+13.6f} {u('Agent')-u('Commit'):+13.6f} "
              f"{gain:+13.6f} {float(obs['gain']):+12.6f}")
    print('Verified',sum(int(r['requests']) for r in tables['datasets']),'test requests')

if __name__ == '__main__':
    check(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'summary')
