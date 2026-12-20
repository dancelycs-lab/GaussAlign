"""Fixed ScanNet ablations and one-sided RGB gain diagnostics."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from gaussalign.io import load_pair
from gaussalign.settings import Settings
from gaussalign.registration import register_gaussian_aware
from experiments.benchmarks.run_scannet_official import official_errors, write_rows


# These three descriptor switches do not change attribute-based refinement.
VARIANTS = {
    'full': {}, 'center_only': dict(settings=Settings(patch_attributes=False)), 'no_rgb_desc': dict(use_color=False),
    'no_opacity_desc': dict(use_opacity=False), 'no_shape_desc': dict(use_covariance=False),
    'spatial_refit': dict(gaussian_refine=False),
    'xyz_bank': dict(use_color=False,use_opacity=False,use_covariance=False,gaussian_refine=False),
    'single': dict(multiscale_ensemble=False),
    'ungated': dict(high_coverage_threshold=2.0),
    'no_graph': dict(use_compatibility=False), 'no_vote': dict(use_hough=False),
}
CASES = [(name,1.,False) for name in VARIANTS]
for g in [1.,.8,.6,.4]:
    if g!=1.:
        CASES.append((f'gain_{g:.1f}',g,False))
    CASES.append((f'corrected_{g:.1f}',g,True))


def match_brightness(source,target):
    """Estimate one scalar from the two maps alone, without knowing the perturbation."""
    w = np.array([.299,.587,.114])
    factor = np.median(target.colors@w)/max(np.median(source.colors@w),1e-8)
    return replace(source,colors=np.clip(source.colors*factor,0,1).astype(np.float32)),float(factor)


def compute(job):
    path,out,(name,gain,corrected) = job
    src,tgt,gt,meta = load_pair(path)
    dest = out/name/(path.stem+'.json')
    if dest.exists():
        return json.loads(dest.read_text())
    if gain!=1:
        src = replace(src,colors=np.clip(src.colors*gain,0,1).astype(np.float32))
    factor = 1.
    if corrected:
        src,factor = match_brightness(src,tgt)
    seed = int(meta['seed'])
    pose,info = register_gaussian_aware(src,tgt,seed=seed,**VARIANTS.get(name,{}))
    e = official_errors(pose,gt)
    ok = e['official_rre_deg']<15 and e['official_rte']<.3 and e['official_rse']<.2
    result = dict(pair=path.stem,method=name,seed=seed,gain=gain,correction=factor,
                  branch=info.get('selected_hypothesis','single_gaussian'),**e,
                  source_threshold_success=int(ok),estimated_scale=float(pose.scale),
                  estimated_rotation=json.dumps(pose.rotation.tolist()),
                  estimated_translation=json.dumps(pose.translation.tolist()))
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,allow_nan=False))
    tmp.replace(dest)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('pairs',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=1)
    args=p.parse_args()
    pairs=sorted(args.pairs.glob('scannet_test_*.npz'))
    if len(pairs)!=82:
        p.error('Expected 82 ScanNet pairs')
    for name,_,_ in CASES:
        (args.out/name).mkdir(exist_ok=True,parents=True)
    jobs = [(path,args.out,case) for case in CASES for path in pairs]
    rows=[]
    with ProcessPoolExecutor(args.workers) as pool:
        for r in pool.map(compute,jobs):
            rows.append(r)
            if len(rows)%82==0:
                print(r['method'],sum(v['source_threshold_success'] for v in rows[-82:]),flush=True)
    write_rows(args.out/'components.csv',rows)


if __name__=='__main__':
    main()
