"""Check the four map-only rendering configurations with the frozen pair ground truths."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from gaussalign.geometry import Sim3
from gaussalign.io import load_pair
from experiments.benchmarks.run_scannet_official import official_errors


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pairs', type=Path)
    parser.add_argument('results', type=Path)
    parser.add_argument('--original',type=Path,default=Path('reference/original.csv'))
    args = parser.parse_args()
    gt = {p.stem:load_pair(p)[2] for p in sorted(args.pairs.glob('scannet_test_*.npz'))}
    if len(gt) != 82:
        parser.error('Expected 82 ScanNet pairs')
    original = {r['pair']:int(r['source_threshold_success']) for r in read(args.original) if r['method']=='ours'}
    if original.keys() != gt.keys():
        parser.error('Missing original results')
    print('method, joint count, mean errors, median errors, virtual-only, direct-only, scales below 0.1')
    for tag in ['virtual','bounded']:
        rows = read(args.results/(tag+'.csv'))
        if len(rows) != 164:
            parser.error('Expected 164 results per file')
        for n in [6,42]:
            method = tag+str(n)
            records = {}
            for row in rows:
                if row['method'] != method:
                    continue
                pair = row['pair']
                if pair in records:
                    raise ValueError('Duplicate pair: '+pair)
                R = np.array(json.loads(row['estimated_rotation']))
                t = np.array(json.loads(row['estimated_translation']))
                s = float(row['estimated_scale'])
                if s<=0 or not np.isclose(np.linalg.det(R),1) or not np.allclose(R.T@R,np.eye(3),atol=1e-6):
                    raise ValueError('Invalid similarity: '+pair)
                errors = official_errors(Sim3(s,R,t),gt[pair])
                for k,v in errors.items():
                    if not np.isfinite(v) or not np.isclose(v,float(row[k]),atol=1e-5,rtol=1e-6):
                        raise ValueError((pair,k,v,row[k]))
                er,et,es = (errors[k] for k in ('official_rre_deg','official_rte','official_rse'))
                ok = int(er<15 and et<.3 and es<.2)
                if ok != int(row['source_threshold_success']):
                    raise ValueError('Decision mismatch: '+pair)
                records[pair] = [ok,er,et,es,ok-original[pair],s]
            if records.keys() != gt.keys():
                raise ValueError('Incomplete set: '+method)
            a = np.array(list(records.values()))
            print(method,int(a[:,0].sum()),np.mean(a[:,1:4],axis=0),np.median(a[:,1:4],axis=0),
                  int((a[:,4]>0).sum()),int((a[:,4]<0).sum()),int((a[:,5]<.1).sum()))


if __name__ == '__main__':
    main()
