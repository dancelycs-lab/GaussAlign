"""Optional FCGF and FCGF+TurboReg adapters. Supply an external FCGF checkout."""
import argparse
import ctypes
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from gaussalign.descriptors import mutual_matches
from gaussalign.geometry import weighted_umeyama
from gaussalign.io import load_pair
from gaussalign.registration import register_geometry_ransac
from experiments.benchmarks.run_suite import extent
from experiments.benchmarks.run_scannet_official import official_errors, write_rows


def feature_map(cloud, model, extract):
    x=cloud.means
    points=((x-np.median(x,axis=0))*4/extent(x)).astype(np.float32)
    y,f=extract(model,points,voxel_size=.025,device='cuda')
    ids=cKDTree(points).query(y)[1]
    features=np.full((len(x),f.shape[1]),np.nan)
    features[ids]=f
    return points,features


def turbo_fit(src,tgt,maps,solver):
    ids=[np.flatnonzero(np.isfinite(x[1]).all(1)) for x in maps]
    i,j,score=mutual_matches(maps[0][1][ids[0]],maps[1][1][ids[1]])
    i,j=ids[0][i],ids[1][j]
    x,y=maps[0][0][i],maps[1][0][j]
    m=solver.run_reg(torch.from_numpy(x).cuda(),torch.from_numpy(y).cuda()).cpu().numpy()
    residual=np.linalg.norm(x@m[:3,:3].T+m[:3,3]-y,axis=1)
    inliers=np.flatnonzero(residual<.10)
    fallback=len(inliers)<3
    if fallback:
        inliers=np.argsort(residual)[:20]
    if not np.isfinite(m).all() or len(inliers)<3:
        raise ValueError('Invalid TurboReg result')
    w=np.exp(-score/max(np.median(score),1e-8))
    return weighted_umeyama(src.means[i[inliers]],tgt.means[j[inliers]],w[inliers]),int(fallback)


def row(path,name,estimate,truth,fallback):
    errors=official_errors(estimate,truth)
    ok=errors['official_rre_deg']<15 and errors['official_rte']<.3 and errors['official_rse']<.2
    return dict(pair=path.stem,method=name,**errors,source_threshold_success=int(ok),
                fallback=fallback,estimated_scale=estimate.scale,
                estimated_rotation=json.dumps(estimate.rotation.tolist()),
                estimated_translation=json.dumps(estimate.translation.tolist()))


def prepare_cuda():
    runtime=Path(torch.__file__).resolve().parents[1]/'nvidia/cu13/lib/libcudart.so.13'
    if runtime.exists():
        ctypes.CDLL(str(runtime),mode=ctypes.RTLD_GLOBAL)


def load_network(fcgf):
    weights=fcgf/'weights/fcgf-3dmatch.pth'
    if hashlib.sha256(weights.read_bytes()).hexdigest()!='a23cfd3d33b5aef2bd2518a51d16acb5a78e554ea89c0d32f052f99b86178e32':
        raise ValueError('Expected the official 3DMatch checkpoint')
    prepare_cuda()
    sys.path.insert(0,str(fcgf.resolve()/'wcn'))
    from convert_me_to_wcn import load_fcgf_from_me
    from features import extract_features
    torch.manual_seed(20260914)
    net,_=load_fcgf_from_me(weights,kernel_perm='reverse',device='cuda')
    net.eval()
    return net, extract_features


def turbo_solver():
    prepare_cuda()
    import turboreg_gpu
    return turboreg_gpu.TurboRegGPU(6000,.012,2000,.10,.10,'MAE')


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('pairs',type=Path)
    p.add_argument('fcgf',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    net,extract_features=load_network(args.fcgf)
    solver=turbo_solver()
    paths=sorted(args.pairs.glob('scannet_test_*.npz'))
    if len(paths)!=82:
        p.error('Expected 82 ScanNet pairs')
    args.output.mkdir(parents=True,exist_ok=True)
    first,second=[],[]
    for path in paths:
        src,tgt,truth,meta=load_pair(path)
        maps=[feature_map(x,net,extract_features) for x in (src,tgt)]
        model,_=register_geometry_ransac(src,tgt,seed=int(meta['seed']),
                                        external_descriptors=[x[1] for x in maps])
        first.append(row(path,'fcgf',model,truth,0))
        fit,fallback=turbo_fit(src,tgt,maps,solver)
        second.append(row(path,'turbo',fit,truth,fallback))
        write_rows(args.output/'fcgf.csv',first)
        write_rows(args.output/'turbo.csv',second)
        print(path.stem,flush=True)


if __name__=='__main__':
    main()
