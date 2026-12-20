"""Offline k=16 support and candidate audit. No truth enters matching."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from gaussalign.descriptors import build_descriptors, mutual_matches
from gaussalign.io import load_pair
from experiments.benchmarks.run_suite import extent


def radius(x):
    return cKDTree(x).query(x, k=16)[0][:, -1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    paths = sorted(p for p in args.data.glob('*.npz') if not p.name.startswith('.'))
    if len(paths) != 20:
        parser.error('Expected the 20 independent pairs')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x',newline='') as handle:
        writer=csv.writer(handle)
        writer.writerow(['pair','divisor','radius_ratio','candidates','inlier_fraction'])
        for path in paths:
            src,tgt,truth,meta=load_pair(path)
            original=radius(src.means)
            order=np.random.default_rng(int(meta['seed'])).permutation(len(src))
            for divisor in (1,2,4):
                keep=np.sort(order[:len(src)//divisor])
                sub=src.subset(keep)
                ratio=radius(sub.means)/np.maximum(original[keep],1e-12)
                i,j,_=mutual_matches(*build_descriptors(sub,tgt))
                error=np.linalg.norm(truth.apply(sub.means[i])-tgt.means[j],axis=1)
                writer.writerow([path.stem,divisor,np.median(ratio),len(i),
                                 np.mean(error < .035*extent(tgt.means))])


if __name__=='__main__':
    main()
