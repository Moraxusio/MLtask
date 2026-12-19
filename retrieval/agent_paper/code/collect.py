"""Consolidate only explicitly named aggregates. No example from a user trace is packaged."""
import csv, sys
from pathlib import Path
P=Path(__file__).resolve().parents[1]
D=P.parent/'private/agent'
SETS=['mooc','junyi','ednet']
def gather(repeat=True):
    for name in ('datasets','rankings','policies','contrasts','strata','routes','audit','curves','timing','probe'):
        rows=[]
        for ds in SETS+([d+'2' for d in SETS] if repeat and name not in ('timing','probe') else []):
            for seed in ([1729,2027,4099] if not ds.endswith('2') and name in ('rankings','policies','contrasts','audit') else [1729]):
                with (D/f'{name}_{ds}-{seed}.csv').open() as src:
                    table=list(csv.DictReader(src))
                    assert all(row['dataset']==ds and int(row['seed'])==seed and None not in row and None not in row.values() for row in table)
                    assert table
                    rows+=table
        with (P/'tables'/f'{name}.csv').open('w') as out:
            w=csv.DictWriter(out,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(name,len(rows))
if __name__=='__main__':
    if sys.argv[1:]: SETS=sys.argv[1:]
    gather()
