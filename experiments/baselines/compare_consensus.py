"""Compare alternative consensus solvers on identical single-branch Gaussian matches."""
import argparse
import io
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from splatreg.mac import mac_pose

from gaussalign.io import load_pair
from gaussalign.descriptors import build_descriptors, mutual_matches
from gaussalign.geometry import Sim3, weighted_umeyama
from experiments.benchmarks.run_scannet_official import official_errors, write_rows
from experiments.benchmarks.run_suite import extent


def normalize(x):
    return (x-np.median(x, axis=0)) * (4.0 / extent(x))


def normals(x, ids):
    d=x[cKDTree(x).query(x[ids],k=24)[1]] - x[ids,None]
    v=np.linalg.eigh(d.transpose(0,2,1)@d)[1][:,:,0]
    v[np.sum(x[ids]*v,axis=1)>0]*=-1
    return v


def dual(binary,src,tgt,i,j,scores,seed):
    x,y=normalize(src),normalize(tgt)
    buf=io.StringIO()
    print(len(x),len(y),len(i),seed,file=buf)
    np.savetxt(buf,x,fmt='%.9g')
    np.savetxt(buf,y,fmt='%.9g')
    np.savetxt(buf,np.column_stack((i,j,normals(x,i),normals(y,j))),fmt=['%d','%d']+['%.9g']*6)
    proc=subprocess.run([str(binary.resolve())],input=buf.getvalue(),capture_output=True,text=True,timeout=90)
    if proc.returncode in (5,6,7):
        return Sim3.identity(),False,False
    proc.check_returncode()
    T=np.loadtxt(io.StringIO(proc.stdout))
    residual=np.linalg.norm(x[i]@T[:3,:3].T+T[:3,3]-y[j],axis=1)
    keep=np.flatnonzero(residual<.1)
    fallback=len(keep)<3
    if fallback:
        keep=np.argsort(residual)[:20]
    weights=np.exp(-scores/max(np.median(scores),1e-8))
    return weighted_umeyama(src[i[keep]],tgt[j[keep]],weights[keep]),True,fallback


def mac(x, y, i, j):
    result=mac_pose(torch.tensor(x[i],dtype=torch.float64),torch.tensor(y[j],dtype=torch.float64),
                    with_scale=True,inlier_tol=float(.035*extent(y)))
    t=result['T'].numpy()
    scale=float(result['scale'])
    model=Sim3(scale,t[:3,:3]/scale,t[:3,3])
    return model, result


def store(out,rows,path,model,gt,valid,flag):
    e=official_errors(model,gt)
    ok=valid and e['official_rre_deg']<15 and e['official_rte']<.3 and e['official_rse']<.2
    rows.append(dict(pair=path.stem,method=out.stem,valid=int(valid),flag=int(flag),
                     **e,source_threshold_success=int(ok),estimated_scale=model.scale,
                     estimated_rotation=json.dumps(model.rotation.tolist()),
                     estimated_translation=json.dumps(model.translation.tolist())))
    write_rows(out,rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('pairs',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('binary',type=Path)
    args=p.parse_args()
    paths=sorted(args.pairs.glob('scannet_test_*.npz'))
    if len(paths)!=82:
        p.error('Expected all 82 pairs')
    args.output.mkdir(parents=True,exist_ok=True)
    macrows,dualrows=[],[]
    for path in paths:
        src,tgt,gt,meta=load_pair(path)
        i,j,scores=mutual_matches(*build_descriptors(src,tgt))
        seed=int(meta['seed'])
        torch.manual_seed(seed)
        x,y=src.means,tgt.means
        model,result=mac(x,y,i,j)
        store(args.output/'mac.csv',macrows,path,model,gt,result['success'],result['truncated'])
        model,valid,fallback=dual(args.binary,x,y,i,j,scores,seed)
        store(args.output/'dual.csv',dualrows,path,model,gt,valid,fallback)
        print(path.stem,flush=True)


if __name__=='__main__':
    main()
