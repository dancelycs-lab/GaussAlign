"""Run TEASER++ with Gaussian or FPFH correspondences, including scale estimation."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import teaserpp_python as teaser
from gaussalign.descriptors import build_descriptors, build_fpfh_descriptors, mutual_matches
from gaussalign.io import load_pair
from gaussalign.geometry import Sim3
from experiments.benchmarks.run_suite import extent
from experiments.benchmarks.run_scannet_official import official_errors, write_rows


def estimate_pose(src, tgt, kind):
    extractor = build_descriptors if kind == 'gaussian' else build_fpfh_descriptors
    i, j, _ = mutual_matches(*extractor(src,tgt))
    settings = teaser.RobustRegistrationSolver.Params()
    settings.estimate_scaling = True
    settings.noise_bound = .035 * extent(tgt.means)
    settings.max_clique_time_limit = 30.0
    solver = teaser.RobustRegistrationSolver(settings)
    solver.solve(src.means[i].T.astype(float),tgt.means[j].T.astype(float))
    result = solver.getSolution()
    scale = float(result.scale)
    R, t = np.asarray(result.rotation), np.asarray(result.translation).ravel()
    valid = (scale > 0 and np.isfinite(scale) and
             np.all(np.isfinite(t)) and np.all(np.isfinite(R)) and np.isclose(np.linalg.det(R),1,atol=1e-5))
    estimate = Sim3(scale,R,t) if valid else Sim3.identity()
    return estimate, valid, len(i)


def evaluate(job):
    path, kind = job
    src, tgt, truth, _ = load_pair(path)
    estimate, valid, matches = estimate_pose(src, tgt, kind)
    e = official_errors(estimate,truth)
    success = valid and e['official_rre_deg'] < 15 and e['official_rte'] < .3 and e['official_rse'] < .2
    return dict(pair=path.stem,method='teaser_'+kind,valid=int(valid),matches=matches,
                **e,source_threshold_success=int(success),estimated_scale=estimate.scale,
                estimated_rotation=json.dumps(estimate.rotation.tolist()),
                estimated_translation=json.dumps(estimate.translation.tolist()))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pairs',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    paths=sorted(args.pairs.glob('scannet_test_*.npz'))
    if len(paths)!=82:
        parser.error('Expected all 82 pairs')
    args.output.mkdir(parents=True,exist_ok=True)
    for kind in ('gaussian','fpfh'):
        with ProcessPoolExecutor(args.workers) as pool:
            rows=list(pool.map(evaluate,[(p,kind) for p in paths]))
        write_rows(args.output/('teaser_'+kind+'.csv'),rows)
