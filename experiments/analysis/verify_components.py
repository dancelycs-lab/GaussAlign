"""Check all ScanNet poses and paired counts, and the rebuilt controlled RGB decisions."""
import argparse
import csv
from pathlib import Path
from statistics import median

import numpy as np

from experiments.benchmarks.components import CASES
from gaussalign.io import load_pair
from experiments.benchmarks.run_scannet_official import official_errors
from experiments.views.verify_gaussreg import unpack


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('pairs',type=Path)
    p.add_argument('results',type=Path)
    p.add_argument('--reference',type=Path,default=Path('reference'))
    args=p.parse_args()
    inputs={}
    for f in sorted(args.pairs.glob('scannet_test_*.npz')):
        _,_,T,m=load_pair(f)
        inputs[f.stem]=(T,int(m['seed']))
    if len(inputs)!=82:
        p.error('Expected all 82 ScanNet pairs')
    ref={(r['pair'],r['variant']):r for r in read(args.reference/'scannet.csv')}
    groups={name:{} for name,_,_ in CASES}
    groups['gaussreg_sampled']={}
    for row in read(args.results/'components.csv')+read(args.results/'gaussreg_sampled.csv'):
        k,v=row['pair'],row['method']
        truth,seed=inputs[k]
        if k in groups[v] or int(row['seed'])!=seed:
            raise ValueError((k,v,'seed or duplicate'))
        e=official_errors(unpack(row),truth)
        if not all(np.isfinite(x) and np.isclose(x,float(row[c]),atol=1e-5,rtol=1e-6) for c,x in e.items()):
            raise ValueError((k,v,'metrics'))
        r,t,s=[e[c] for c in ('official_rre_deg','official_rte','official_rse')]
        ok=int(r<15 and t<.3 and s<.2)
        if ok!=int(row['source_threshold_success']):
            raise ValueError((k,v,'decision'))
        if v in ('full','no_graph','no_vote'):
            if not np.allclose([r,t,s,ok],[float(ref[k,v][c]) for c in ('rre_deg','rte','rse','success')],atol=1e-5):
                raise ValueError((k,v,'original comparison'))
        groups[v][k]=(ok,r,t,s)
    print('variant joint lost gained median-RRE median-RTE median-RSE')
    for name,g in groups.items():
        if g.keys()!=inputs.keys():
            raise ValueError('Missing pair in '+name)
        delta=[g[k][0]-groups['full'][k][0] for k in inputs]
        print(name,sum(x[0] for x in g.values()),delta.count(-1),delta.count(1),
              *(round(median(x[j] for x in g.values()),6) for j in [1,2,3]))
    rows=read(args.results/'controlled_gain.csv')
    if len(rows)!=80:
        raise ValueError('Expected 80 controlled trials')
    for gain in ['1.0','0.8','0.6','0.4']:
        for flag in ['0','1']:
            batch=[r for r in rows if r['gain']==gain and r['corrected']==flag]
            expected={(a,str(b)) for a in ['lego','robot_scene'] for b in [11,23,37,51,79]}
            if {(r['scene'],r['seed']) for r in batch}!=expected:
                raise ValueError('Controlled trial set')
            for r in batch:
                ok=float(r['rre_deg'])<5 and float(r['rte'])<.05 and float(r['rse_percent'])<5
                if int(ok)!=int(r['success']):
                    raise ValueError('Controlled decision')
            print('controlled',gain,flag,sum(int(r['success']) for r in batch),'/10')


if __name__=='__main__':
    main()
