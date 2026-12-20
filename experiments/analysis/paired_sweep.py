"""Summarize the fixed one-factor diagnostics on the two different benchmarks."""
import argparse
import csv
from pathlib import Path
from statistics import median
import math

from experiments.benchmarks.run_suite import SWEEP


def load(path, n, variants):
    rows = {v:{} for v in variants}
    with path.open(newline='') as f:
        for r in csv.DictReader(f):
            v = r['variant']
            if v not in variants:
                raise ValueError('Unexpected variant '+v)
            if r['pair'] in rows[v]:
                raise ValueError('Duplicate record')
            rows[v][r['pair']] = r
    base = rows['full']
    if len(base)!=n:
        raise ValueError('Incorrect pair count')
    for v,group in rows.items():
        if group.keys()!=base.keys():
            raise ValueError('Incomplete '+v)
        for k,r in group.items():
            if any(r[t]!=base[k][t] for t in ['seed','source_n','target_n','gt_scale']):
                raise ValueError('Inconsistent metadata')
            er,et,es=[float(r[c]) for c in ('rre_deg','rte','rse')]
            if not all(math.isfinite(x) and x>=0 for x in [er,et,es]):
                raise ValueError('Invalid errors')
            ok = er<15 and et<.3 and es<.2 if n==82 else er<5 and et<.05 and es<5
            if int(ok)!=int(r['success']):
                raise ValueError('Success mismatch')
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    root=p.parse_args().directory
    variants=['full',*SWEEP]
    for name,n in [('sensitivity',30),('scannet_sensitivity',82)]:
        runs=load(root/(name+'.csv'),n,variants)
        base=runs['full']
        original=load(root/'scannet.csv',82,['full','no_graph','no_vote']) if n==82 else load(root/'stress.csv',30,['full'])
        if base.keys()!=original['full'].keys():
            raise ValueError('Different pairs')
        for k,r in base.items():
            ref=original['full'][k]
            for metric in ['success','rre_deg','rte','rse']:
                if not math.isclose(float(r[metric]),float(ref[metric]),rel_tol=1e-5,abs_tol=1e-5):
                    raise ValueError('Default differs: '+k+' '+metric)
        print(name, 'success lost gained median_RRE median_RTE median_RSE')
        for v,group in runs.items():
            delta=[int(r['success'])-int(base[k]['success']) for k,r in group.items()]
            print(v,sum(int(r['success']) for r in group.values()),delta.count(-1),delta.count(1),
                  *(round(median(float(r[k]) for r in group.values()),7) for k in ['rre_deg','rte','rse']))


if __name__=='__main__':
    main()
