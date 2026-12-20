"""Positive control, separate from the test set: identical rendered inputs on both sides."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.views.gaussreg_virtual import load, seed_all, refine_inputs


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['repo','weights','synthetic_scene']:
        p.add_argument(name,type=Path)
    args = p.parse_args()
    repo = args.repo.resolve()
    sys.path.insert(0,str(repo))
    api,_,net = load(repo,args.weights,'fine')
    seed_all(7351)
    select = refine_inputs(api)
    batch,ids,_ = select(str(args.synthetic_scene),*[torch.eye(4,device='cuda') for _ in range(4)])
    for field in ['imgs','intrinsics','extrinsics','depth_range']:
        batch['B_'+field] = batch['A_'+field].clone()
    batch['src_extrinsics'] = batch['ref_extrinsics'].clone()
    pred = net(api.to_cuda(batch))
    M = pred['estimated_transform'].cpu().numpy()
    n = len(pred['src_corr_points'])
    print('Identical views',ids,'correspondences',n,'matrix',M)
    if n<4 or not np.allclose(M,np.eye(4),atol=1e-3):
        raise ValueError('Expected nonempty correspondences and an identity prediction')


if __name__=='__main__':
    main()
