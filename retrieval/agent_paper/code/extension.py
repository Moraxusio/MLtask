"""Course supplement. Refit one-shot policies on block 2, evaluate on block 3.
Only aggregate results leave the experiment directory.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from evaluate import bootstrap, matrix
from policy import learn, pred
from rank import query

ROOT = Path(__file__).resolve().parents[2]
COST = .005 * np.array([0, 1, 1, 2])


def ridge(x, y, test, use_log=True):
    # log transforms preserve order, except that -1 remains the start sentinel.
    def transform(v):
        a = v.astype(float)
        if not use_log:
            return a
        for j in (0, 1, 3, 4, 5):
            a[:, j] = np.where(a[:, j] < 0, -1., np.log1p(np.maximum(0, a[:, j])))
        return a
    train, test = transform(x), transform(test)
    mu, sigma = train.mean(0), train.std(0)
    sigma[sigma == 0] = 1
    z = (train - mu) / sigma
    # Mean squared loss, lambda=.01, unpenalized intercept.
    lhs = z.T @ z + .01 * len(z) * np.eye(z.shape[1])
    w = np.linalg.solve(lhs, z.T @ (y - y.mean(0)))
    return (test - mu) / sigma @ w + y.mean(0)


def evaluate_cohort(ds, work, results):
    def log(table, **row):
        results[table].append(dict(dataset=ds, **row))
    d = dict(np.load(work / 'data' / f'{ds}.npz'))
    q = query(d)
    sp = d['split'][q]
    train, test = sp == 2, sp == 3
    assert np.all(np.diff(sp) >= 0)
    users = d['u'][q[test]]
    ok = d['active'][q[test]]
    n = len(users)
    counts = np.unique(users, return_counts=True)[1]
    assert n - ok.sum() == len(counts)
    size = np.diff(d['off'])[q[test][ok] + 1]
    log('profile', multi_target=int((size > 1).sum()), median_requests=np.median(counts),
        p95_requests=np.percentile(counts, 95), max_requests=counts.max(),
        top10_share=np.sort(counts)[-int(np.ceil(.1*len(counts))):].sum()/n)
    with np.load(work / f'{ds}.npz') as m:
        x, test_x = m['x'][train], m['x'][test]
    with np.load(work / f'{ds}-1729.npz') as out:
        y = matrix(out, 'y')
        r = matrix(out, 'r')[train.sum():]
    tr, te = y[:train.sum()], y[train.sum():]
    assert len(x) == len(tr) and len(te) == n and not te[~ok].any()
    target = tr[:, 1:] - tr[:, :1]
    trace = dict(np.load(work / f'trace-{ds}-1729.npz'))
    predictions = {'RawRidge': ridge(x, target, test_x, use_log=False),
                   'Ridge': ridge(x, target, test_x)}
    for name, cols in [('Context4', slice(0, 4)), ('Graph6', slice(4, 10)), ('Commit', slice(0, 10))]:
        predictions[name] = np.column_stack([
            pred(learn(x[:, cols], g), test_x[:, cols]) for g in target.T])
    ix = np.arange(n)
    utilities, rows = {}, {}
    for name, p in predictions.items():
        a = np.column_stack((np.zeros(n), p - COST[1:])).argmax(1)
        if name == 'Commit':
            np.testing.assert_array_equal(a, trace['Commit'])
        reward = te[ix, a]
        utilities[name] = reward - COST[a]
        rows[name] = dict(method=name, calls=np.mean(COST[a]/.005), utility=utilities[name].mean(),
                          ndcg=reward[ok].mean(), recall=r[ix, a][ok].mean(),
                          mse=np.mean((p - (te[:, 1:]-te[:, :1]))**2))
    diffs = np.column_stack([utilities['Commit'] - u for u in utilities.values()])
    ci, macro = bootstrap(diffs, users)
    for j, row in enumerate(rows.values()):
        log('ablation', **row, delta=diffs[:, j].mean(), lo95=ci[j, 0], hi95=ci[j, 1], macro=macro[j])
    # Where does the visible-vs-blind contrast come from? Whole-stream denominator.
    a, b, root = (trace[k] for k in ('Agent', 'Blind', 'Stop'))
    assert all(((s == root) | ((s == 3) & (root > 0))).all() for s in (a, b))
    delta = te[ix, a] - te[ix, b] - (COST[a] - COST[b])
    assert np.allclose(delta, ((a==3).astype(int)-(b==3).astype(int))*(te[:, 3]-te[ix, root]-.005))
    for action, mask in [('extra', a>b), ('skip', a<b)]:
        log('switches', action=action, changed=mask.sum(), wins=(delta[mask]>1e-12).sum(),
            losses=(delta[mask]<-1e-12).sum(), gain=delta[mask].sum()/n,
            positive=delta[mask & (delta>0)].sum()/n, negative=delta[mask & (delta<0)].sum()/n)
    stats = json.loads((work / 'results' / f'sequence_{ds}_align_1729.json').read_text())
    for rec in stats['trace']:
        log('training', epoch=rec['epoch'], ce=rec['ce'])


def main(sets, root=ROOT, tables=None):
    work = root / 'private/agent'
    tables = tables or root / 'agent_paper/tables'
    results = defaultdict(list)
    for ds in sets:
        evaluate_cohort(ds, work, results)
        evaluate_cohort(ds+'2', work, results)
        if ds != 'ednet':
            row = json.loads((root / f'results/{ds}_input.json').read_text())
            results['cleaning'].append({k:row[k] for k in ('dataset','raw','removed','first')})
    for table, rows in results.items():
        with (tables / f'{table}.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        print(table, len(rows))


if __name__ == '__main__':
    main(sys.argv[1:] or ['mooc', 'junyi', 'ednet'])
