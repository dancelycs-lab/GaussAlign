"""Locate sensitivity to re-decoding on pairs whose success label changed."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path

from gaussalign.io import load_pair
from gaussalign.registration import register_gaussian_aware
from gaussalign.geometry import registration_errors
from experiments.benchmarks.run_scannet_official import official_errors


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archived',type=Path)
    parser.add_argument('rebuilt',type=Path)
    parser.add_argument('reference',type=Path)
    parser.add_argument('rerun',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    with args.out.open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['suite','pair','field_from_rebuild','success','hypothesis'])
        for name in ['gsa','scannet']:
            def labels(root):
                with (root/(name+'.csv')).open() as h:
                    return {r['pair']:r['success'] for r in csv.DictReader(h) if r['variant']=='full'}
            old,new=labels(args.reference),labels(args.rerun)
            for pair in sorted(old):
                if old[pair]==new[pair]:
                    continue
                a,b,gt,m=load_pair(args.archived/name/(pair+'.npz'))
                c,d,_,_=load_pair(args.rebuilt/name/(pair+'.npz'))
                for field in ['covariances','opacities','scales']:
                    x=replace(a,**{field:getattr(c,field)})
                    y=replace(b,**{field:getattr(d,field)})
                    est,info=register_gaussian_aware(x,y,seed=int(m['seed']))
                    if name=='scannet':
                        e=official_errors(est,gt)
                        ok=e['official_rre_deg']<15 and e['official_rte']<.3 and e['official_rse']<.2
                    else:
                        e=registration_errors(est,gt,m['scene_extent'])
                        ok=e['rre_deg']<5 and e['rte']<.05 and e['rse_percent']<5
                    w.writerow([name,pair,field,int(ok),info['selected_hypothesis']])
                    f.flush()


if __name__=='__main__':
    main()
