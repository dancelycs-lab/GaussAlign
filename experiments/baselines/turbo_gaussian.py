"""Use TurboReg with precisely the same descriptor candidates as MAC and DualReg."""
from pathlib import Path
import argparse
import ctypes
import torch
import numpy as np
from gaussalign.descriptors import build_descriptors
from gaussalign.io import load_pair
from experiments.baselines.compare_fcgf import extent, row, turbo_fit, write_rows


def gaussian_maps(src, tgt):
    features=build_descriptors(src,tgt)
    maps=[(((c.means-np.median(c.means,axis=0))*4/extent(c.means)).astype('float32'),d)
          for c,d in zip((src,tgt),features)]
    return maps


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('pairs',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    runtime=Path(torch.__file__).resolve().parents[1]/'nvidia/cu13/lib/libcudart.so.13'
    if runtime.exists():
        ctypes.CDLL(str(runtime),mode=ctypes.RTLD_GLOBAL)
    import turboreg_gpu
    torch.manual_seed(20260914)
    solver=turboreg_gpu.TurboRegGPU(6000,.012,2000,.10,.10,'MAE')
    paths=sorted(args.pairs.glob('scannet_test_*.npz'))
    if len(paths)!=82:
        p.error('Expected all 82 ScanNet pairs')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    rows=[]
    for path in paths:
        src,tgt,truth,_=load_pair(path)
        maps=gaussian_maps(src,tgt)
        fit,fallback=turbo_fit(src,tgt,maps,solver)
        rows.append(row(path,'turbo_gaussian',fit,truth,fallback))
    write_rows(args.output,rows)


if __name__=='__main__':
    main()
