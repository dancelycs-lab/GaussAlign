"""Rebuild the controlled single-branch RGB test with and without median brightness matching."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import numpy as np

from gaussalign.io import load_gaussian_ply
from gaussalign.benchmark import make_pair
from gaussalign.geometry import registration_errors
from gaussalign.registration import register_gaussian_aware
from experiments.benchmarks.components import match_brightness
from experiments.benchmarks.run_scannet_official import write_rows


def evaluate(job):
    root,scene,seed=job
    cloud=load_gaussian_ply(root/scene/'point_cloud.ply')
    src,tgt,gt,meta=make_pair(cloud,seed,overlap=.5,max_points=3500,outlier_ratio=.08,
        position_noise_ratio=.08,attribute_noise=.025,max_rotation_deg=180.,scale_range=(.7,1.45))
    rows=[]
    for gain in (1.,.8,.6,.4):
        source=replace(src,colors=np.clip(src.colors*gain,0,1).astype(np.float32))
        for corrected in (False,True):
            a,factor=match_brightness(source,tgt) if corrected else (source,1.)
            pose,_=register_gaussian_aware(a,tgt,seed=seed,multiscale_ensemble=False,descriptor_k=16)
            e=registration_errors(pose,gt,float(meta['scene_extent']))
            ok=e['rre_deg']<5 and e['rte']<.05 and e['rse_percent']<5
            rows.append(dict(scene=scene,seed=seed,gain=gain,corrected=int(corrected),
                correction=factor,success=int(ok),**e))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=1)
    a=p.parse_args()
    jobs=[(a.inputs,s,k) for s in ['lego','robot_scene'] for k in [11,23,37,51,79]]
    with ProcessPoolExecutor(a.workers) as pool:
        rows=[r for group in pool.map(evaluate,jobs) for r in group]
    write_rows(a.out,rows)


if __name__=='__main__':
    main()
