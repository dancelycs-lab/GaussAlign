"""Recompute every baseline error from its saved Sim(3) and the supplied official pair."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from gaussalign.geometry import Sim3
from gaussalign.io import load_pair
from experiments.benchmarks.run_scannet_official import official_errors

ADDITIONAL=['shot','fcgf','teaser_fpfh','teaser_gaussian','turbo','turbo_gaussian','mac','dual','splatreg']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pairs',type=Path)
    parser.add_argument('results',type=Path)
    args=parser.parse_args()
    truth={p.stem:load_pair(p)[2] for p in sorted(args.pairs.glob('scannet_test_*.npz'))}
    if len(truth)!=82:
        parser.error('Expected all 82 official inputs')
    methods={}
    for name in ['original']+ADDITIONAL:
        with (args.results/(name+'.csv')).open(newline='') as f:
            for row in csv.DictReader(f):
                method,pair=row['method'],row['pair']
                seen=methods.setdefault(method,{})
                if pair in seen or pair not in truth:
                    raise ValueError('Duplicate or unexpected pair: '+pair)
                R=np.array(json.loads(row['estimated_rotation']))
                t=np.array(json.loads(row['estimated_translation']))
                scale=float(row['estimated_scale'])
                if scale<=0 or not np.isclose(np.linalg.det(R),1,atol=1e-5) or not np.allclose(R.T@R,np.eye(3),atol=1e-5):
                    raise ValueError('Invalid similarity: '+pair)
                e=official_errors(Sim3(scale,R,t),truth[pair])
                for k,v in e.items():
                    if not np.isfinite(v) or not np.isclose(v,float(row[k]),atol=1e-5,rtol=1e-6):
                        raise ValueError((method,pair,k,v,row[k]))
                ok=e['official_rre_deg']<15 and e['official_rte']<.3 and e['official_rse']<.2
                if int(ok)!=int(row['source_threshold_success']):
                    raise ValueError('Decision mismatch: '+pair)
                seen[pair]=[int(ok),e['official_rre_deg'],e['official_rte'],e['official_rse']]
    if set(methods)!=set(ADDITIONAL+['ours','geometry_ransac','fpfh_ransac','icp']):
        raise ValueError('Unexpected methods')
    for name,records in methods.items():
        if records.keys()!=truth.keys():
            raise ValueError('Incomplete method: '+name)
        data=np.array(list(records.values()))
        print(name,int(data[:,0].sum()),'/ 82',*np.round(np.median(data[:,1:],axis=0),6))


if __name__=='__main__':
    main()
