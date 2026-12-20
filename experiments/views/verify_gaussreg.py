"""Recompute ScanNet metrics, verify fine-stage composition and report invalid increments."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from gaussalign.geometry import Sim3
from gaussalign.io import load_pair
from experiments.benchmarks.run_scannet_official import official_errors

METHODS = ('gaussreg_coarse','gaussreg_virtual','gaussreg_shared')


def unpack(row):
    rot = np.asarray(json.loads(row['estimated_rotation']))
    tr = np.asarray(json.loads(row['estimated_translation']))
    s = float(row['estimated_scale'])
    if not (s>0 and np.allclose(rot.T@rot,np.eye(3),atol=1e-6) and np.isclose(np.linalg.det(rot),1)):
        raise ValueError('Invalid pose')
    return Sim3(s,rot,tr)


def audit(pairs, files):
    truth = {p.stem:load_pair(p)[2] for p in sorted(pairs.glob('scannet_test_*.npz'))}
    if len(truth)!=82:
        raise ValueError('Expected all official pairs')
    tables = {k:{} for k in METHODS}
    for path in files:
        with path.open(newline='') as f:
            for row in csv.DictReader(f):
                table = tables[row['method']]
                if row['pair'] in table:
                    raise ValueError('Duplicate result')
                table[row['pair']] = row
    results = {}
    for name,table in tables.items():
        if table.keys()!=truth.keys():
            raise ValueError('Incomplete '+name)
        values = []
        for key,gt in truth.items():
            row = table[key]
            pose = unpack(row)
            errors = official_errors(pose,gt)
            for metric,value in errors.items():
                if not np.isfinite(value) or not np.isclose(value,float(row[metric]),atol=1e-5,rtol=1e-6):
                    raise ValueError((key,name,metric,value,row[metric]))
            r,t,s = (errors[m] for m in ['official_rre_deg','official_rte','official_rse'])
            ok = int(r<15 and t<.3 and s<.2)
            if ok!=int(row['source_threshold_success']):
                raise ValueError('Decision mismatch')
            bad = identity = repeated = tiny = False
            if name!=METHODS[0]:
                views = np.array(json.loads(row['selected_views']))
                if views.shape!=(2,5) or (views<0).any() or (views>=42).any():
                    raise ValueError('Invalid selection')
                repeated = any(len(set(v))<5 for v in views)
                raw = json.loads(row['delta'])
                delta = np.asarray(raw)
                bad = raw is None or not np.isfinite(delta).all() or np.linalg.det(delta[:3,:3])<=0
                if int(bad)!=int(row['invalid_delta']):
                    raise ValueError('Incorrect fallback flag')
                coarse = unpack(tables[METHODS[0]][key]).matrix()
                if not bad:
                    identity = np.array_equal(delta,np.eye(4))
                    tiny = np.linalg.norm(delta[:3,:3])/np.sqrt(3)<0.1
                expected = coarse if bad else delta@coarse
                if not np.allclose(pose.matrix(),expected,rtol=2e-5,atol=2e-5):
                    raise ValueError(('Composition mismatch',key,name))
            values.append([r,t,s,ok,bad,identity,ok and not bad,ok and not bad and not identity,
                           int(row['correspondences'])==0,repeated,tiny])
        a = np.array(values)
        summary = dict(zip(('joint','invalid','identity','joint_no_fallback','joint_changed',
                            'empty','repeated_view','small_increment'),a[:,3:].sum(0).astype(int).tolist()))
        summary.update(mean=a[:,:3].mean(0).tolist(),median=np.median(a[:,:3],axis=0).tolist())
        results[name] = summary
    return results


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pairs',type=Path)
    parser.add_argument('gaussreg',type=Path)
    parser.add_argument('shared',type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.pairs,[args.gaussreg,args.shared]),indent=2))
