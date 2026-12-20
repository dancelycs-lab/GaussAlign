"""Evaluate PCL SHOT352 with the same backend used for FPFH."""
import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from gaussalign.io import load_pair
from gaussalign.registration import register_geometry_ransac
from experiments.benchmarks.run_scannet_official import official_errors, write_rows


def descriptor(x, binary):
    # Three times the median 24-neighbor radius, separately per map.
    radius = 3 * np.median(cKDTree(x).query(x,k=24)[0][:,-1])
    data = subprocess.run([str(binary.resolve()),str(len(x)),str(radius)],
                          input=x.astype(np.float32).tobytes(),stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE,check=True)
    return np.frombuffer(data.stdout, dtype=np.float32).reshape(len(x),352)


def evaluate(job):
    path,binary = job
    src,tgt,truth,meta = load_pair(path)
    features = [descriptor(cloud.means, binary) for cloud in (src,tgt)]
    estimate,_ = register_geometry_ransac(src,tgt,seed=int(meta['seed']),external_descriptors=features)
    e = official_errors(estimate,truth)
    success = e['official_rre_deg'] < 15 and e['official_rte'] < .3 and e['official_rse'] < .2
    return dict(pair=path.stem, method='shot', **e, source_threshold_success=int(success),
                estimated_scale=estimate.scale, estimated_rotation=json.dumps(estimate.rotation.tolist()),
                estimated_translation=json.dumps(estimate.translation.tolist()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pairs', type=Path)
    parser.add_argument('binary',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--workers',type=int,default=1)
    args = parser.parse_args()
    paths = sorted(args.pairs.glob('scannet_test_*.npz'))
    if len(paths)!=82:
        parser.error('Expected all 82 pairs')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        rows=list(pool.map(evaluate, [(p,args.binary) for p in paths]))
    write_rows(args.output,rows)
