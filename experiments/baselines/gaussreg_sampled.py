"""GaussReg coarse control on exactly the same 4,500 primitives as GaussAlign."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from gaussalign.io import load_pair
from experiments.views.gaussreg_virtual import coarse, load, record, seed_all
from experiments.benchmarks.run_scannet_official import write_rows


def frozen_features(cloud):
    # Frozen arrays already include the benchmark coordinate transformations.
    # The upstream network expects opacity followed by RGB on a 0-255 scale.
    if len(cloud)!=4500:
        raise ValueError('Expected 4,500 primitives')
    return cloud.means.astype(np.float64), np.column_stack(
        (cloud.opacities,255.*cloud.colors)).astype(np.float32)


def predict_sampled(net, src, tgt):
    def read(side,limit,frame):
        return frozen_features({'A':tgt,'B':src}[side])
    # Retain the released centering, rescaling, graph and inference.
    with patch.object(net[0],'_load_point_cloud_from_ply',read):
        M,n=coarse(net,('A','B'),(np.eye(4),np.eye(4)))
    return M, n


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['repo','weights','pairs','out']:
        p.add_argument(name,type=Path)
    p.add_argument('--subset',type=int,nargs=3,metavar=('START','STOP','STEP'))
    args=p.parse_args()
    repo=args.repo.resolve()
    sys.path.insert(0,str(repo))
    net=load(repo,args.weights,'coarse')
    args.out.mkdir(parents=True,exist_ok=True)
    pairs=sorted(args.pairs.glob('scannet_test_*.npz'))
    if len(pairs)!=82:
        p.error('Expected all 82 input pairs')
    if args.subset:
        pairs=pairs[slice(*args.subset)]
    rows=[]
    for i,path in enumerate(pairs,1):
        cache=args.out/(path.stem+'.json')
        if not cache.exists():
            src,tgt,gt,meta=load_pair(path)
            seed=int(meta['seed'])
            seed_all(seed)
            M,n=predict_sampled(net,src,tgt)
            row=record(path.stem[len('scannet_test_'):],'gaussreg_sampled',seed,M,n,gt)
            tmp=cache.with_suffix('.tmp')
            tmp.write_text(json.dumps(row,allow_nan=False))
            tmp.replace(cache)
        rows.append(json.loads(cache.read_text()))
        print(i,path.stem,rows[-1]['correspondences'],rows[-1]['source_threshold_success'],flush=True)
    if not args.subset:
        write_rows(args.out/'gaussreg_sampled.csv',rows)


if __name__=='__main__':
    main()
