"""Recompute paper statistics and compare per-pair decisions to supplied references."""
import argparse
import csv
import math
from pathlib import Path
from statistics import median


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def summarize(rows):
    return [sum(int(r['success']) for r in rows), len(rows),
            *(round(median(float(r[k]) for r in rows), 7) for k in ('rre_deg','rte','rse'))]


def index(rows):
    index = {(r['pair'], r['variant']): r for r in rows}
    if len(index) != len(rows):
        raise ValueError('Duplicate rows')
    return index


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--reference',type=Path)
    args=parser.parse_args()
    differences=0
    for name,n in [('scannet',82),('independent',20),('stress',30),('gsa',13),('sensitivity',30)]:
        rows=read(args.results/(name+'.csv'))
        lookup=index(rows)
        print(name,'success / count, median RRE RTE RSE, losses gains')
        for v in dict.fromkeys(r['variant'] for r in rows):
            sub=[r for r in rows if r['variant']==v]
            if len(sub)!=n:
                raise ValueError('Missing pairs: '+v)
            deltas=[int(r['success'])-int(lookup[r['pair'],'full']['success']) for r in sub]
            print(v,*summarize(sub),deltas.count(-1),deltas.count(1))
        if args.reference:
            ref=index(read(args.reference/(name+'.csv')))
            if ref.keys()!=lookup.keys():
                raise ValueError('Unexpected pairs or variants: '+name)
            for key,r in lookup.items():
                if any(not math.isclose(float(r[k]),float(ref[key][k]),abs_tol=1e-5,rel_tol=1e-5)
                       for k in ['rre_deg','rte','rse','success']):
                    print('Difference',name,key)
                    differences+=1
        if name=='scannet':
            for title,subset in [('all',lambda x:True),('low',lambda x:x<.3),('high',lambda x:x>=.5)]:
                for a,b in [(-1,.28),(.28,.32),(.32,math.inf)]:
                    sub=[r for r in rows if r['variant']=='full' and subset(float(r['overlap']))
                         and a<float(r['abs_log_bias'])<=b]
                    print(title,a,b,sum(int(r['success']) for r in sub),len(sub))
    rows=read(args.results/'density.csv')
    if len({(r['pair'],r['divisor']) for r in rows})!=60:
        raise ValueError('Incomplete density audit')
    for div in ('1','2','4'):
        print('density divisor',div,*(median(float(r[k]) for r in rows if r['divisor']==div)
                                      for k in ('radius_ratio','inlier_fraction')))
    if args.reference:
        reference_rows=read(args.reference/'density.csv')
        baseline={(r['pair'],r['divisor']):r for r in reference_rows}
        for r in rows:
            ref=baseline[r['pair'],r['divisor']]
            if any(not math.isclose(float(r[k]), float(ref[k]), abs_tol=1e-5,rel_tol=1e-5)
                   for k in ['radius_ratio','inlier_fraction','candidates']):
                differences+=1
                print('Density mismatch',r['pair'],r['divisor'])
    for name in ['shot','splatreg','teaser_fpfh','teaser_gaussian','fcgf','turbo','turbo_gaussian','dual','mac']:
        path=args.results/(name+'.csv')
        if path.exists():
            rows=read(path)
            if len(rows)!=82 or len({r['pair'] for r in rows})!=82:
                raise ValueError('Expected 82 distinct results')
            print(name,sum(int(r['source_threshold_success']) for r in rows),
                  *(median(float(r[k]) for r in rows)
                    for k in ['official_rre_deg','official_rte','official_rse']))
    if differences:
        raise SystemExit(f'{differences} differing rows')


if __name__=='__main__':
    main()
