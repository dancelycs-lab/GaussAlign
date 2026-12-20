"""Secondary control: render both maps from the target rig after coarse alignment."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

from experiments.views.gaussreg_virtual import load, seed_all, fine, refine_inputs, record
from experiments.views.prepare_virtual_gaussreg import export_side
from experiments.data.build_scannet_official_benchmark import PLY_SUFFIX, sim3_from_matrix
from experiments.benchmarks.run_scannet_official import write_rows


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ['repo','weights','root','coarse','out']:
        parser.add_argument(arg,type=Path)
    parser.add_argument('--available',action='store_true',help='Process only complete coarse records')
    args = parser.parse_args()
    repo = args.repo.resolve()
    sys.path.insert(0,str(repo))
    net = load(repo,args.weights,'fine')
    selector = refine_inputs(net[0])
    payload = np.load(args.root/'test_transformations.npz',allow_pickle=True)['transformations'].item()
    args.out.mkdir(parents=True,exist_ok=True)
    scenes = sorted(payload['ref_transformations_list'])
    if len(scenes)!=82:
        parser.error('Expected all 82 scenes')
    rows = []
    for scene in scenes:
        source = args.coarse/(scene+'.json')
        if not source.exists() and args.available:
            continue
        out = args.out/(scene+'.json')
        if not out.exists():
            c = json.loads(source.read_text())[0]
            assert c['method']=='gaussreg_coarse' and c['pair']=='scannet_test_'+scene
            seed_all(c['seed'])
            M = np.eye(4,dtype=np.float32)
            M[:3,:3] = c['estimated_scale']*np.array(json.loads(c['estimated_rotation']))
            M[:3,3] = json.loads(c['estimated_translation'])
            frames = [payload[k+'_transformations_list'][scene] for k in ['ref','src']]
            transforms = [sim3_from_matrix(a) for a in frames]
            transforms[1] = sim3_from_matrix(M).compose(transforms[1])
            with tempfile.TemporaryDirectory() as tmp:
                rig = None
                for side,T in zip(['A','B'],transforms):
                    rig = export_side(args.root/'test'/scene/side/PLY_SUFFIX,Path(tmp)/side,T,rig)
                seed_all(c['seed'])
                final,m,A,B,delta = fine(net,selector,Path(tmp),frames,M)
            invalid = not np.isfinite(delta).all() or np.linalg.det(delta[:3,:3].astype(float))<=0
            if invalid:
                final = M
            truth = sim3_from_matrix(payload['gt_transformations_list'][scene])
            row = record(scene,'gaussreg_shared',c['seed'],final,m,truth,[A,B])
            row.update(invalid_delta=int(invalid),delta=json.dumps(delta.tolist()) if np.isfinite(delta).all() else 'null')
            tmpfile = out.with_suffix('.tmp')
            tmpfile.write_text(json.dumps(row,allow_nan=False))
            tmpfile.replace(out)
            torch.cuda.empty_cache()
        rows.append(json.loads(out.read_text()))
        print(len(rows),scene,rows[-1]['correspondences'],rows[-1]['official_rre_deg'])
    if len(rows)==82:
        write_rows(args.out/'shared.csv',rows)


if __name__=='__main__':
    main()
