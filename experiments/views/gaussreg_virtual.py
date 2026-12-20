"""Run GaussReg coarse and virtual-view refinement with external author code."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import random
import sys
import tempfile
import textwrap

import numpy as np
import torch
from experiments.views.prepare_virtual_gaussreg import export_side
from experiments.data.build_scannet_official_benchmark import PLY_SUFFIX, sim3_from_matrix
from experiments.benchmarks.run_scannet_official import official_errors, write_rows

SHA = {'coarse':'83389d3bf0f2235f98ed0873e026c44635cbaeca2ea8a0d0d40c130f8ad896d4',
       'fine':'21e827871ff38885fda1fd328a1113b70720edbfc1a13cd4a80af96a749a7e20'}


def load(repo, weights, stage):
    # The released scripts use the same unqualified module names in both folders.
    sub = 'geotransformer.gaussian_splatting.indoor' + ('.image_refine' if stage=='fine' else '')
    directory = repo/'experiments'/sub
    expected = ('eba1cf438cd1db42a8f7b32ce028ee8d862012589d0df178f03dc8d2fd218d50' if stage=='fine'
                else '6044cb6b47e06a2688df57cb7de9b63a9379807eb905c6c87a51a75a8ba2af26')
    if hashlib.sha256((directory/'test.py').read_text().encode()).hexdigest()!=expected:
        raise ValueError('Use the pinned GaussReg refine checkout, see VIRTUAL_VIEWS.md')
    for name in ['test','config','model','backbone','loss']:
        sys.modules.pop(name,None)
    sys.path.insert(0,str(directory))
    api = importlib.import_module('test')
    sys.path.pop(0)
    assert Path(api.__file__).resolve()==directory/'test.py'
    path = weights/(stage+'_registration.pth.tar')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA[stage]:
        raise ValueError('Unexpected checkpoint: '+str(path))
    state = torch.load(path,map_location='cpu',weights_only=True)
    cfg = api.make_cfg()
    net = api.create_model(cfg)
    net.load_state_dict(state['model'],strict=True)
    print(stage,'epoch',state['epoch'],'iteration',state['iteration'],'tensors',len(state['model']))
    return api, cfg, net.cuda().eval()


def refine_inputs(api):
    # The upstream view selector is inline in main(). Reuse just its input block
    # from the trusted, pinned checkout, excluding weight loading and evaluation.
    source = Path(api.__file__).read_text()
    block = source[source.index('        ply1_camera_path ='):source.index('        # prediction', source.index('        ply1_camera_path ='))]
    warp = api.homo_warping
    def chunks(src,ref,d,h,w):
        return torch.cat([warp(src[i:i+24],ref[i:i+24],d[i:i+24],h,w)
                          for i in range(0,len(src),24)])
    env = dict(vars(api), homo_warping=chunks)
    header = 'def select(scene_path, ref_transform, src_transform, estimated_transform, gt_transform, device="cuda", num_sample=30):\n'
    exec(header+textwrap.indent(textwrap.dedent(block),'    ')+'    return data_dict, A_ids, B_ids\n',env)
    return env['select']


def seed_all(seed):
    import open3d as o3d
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    o3d.utility.random.seed(seed % (2**31-1))


def coarse(data, paths, transforms):
    api,cfg,net = data
    d = api.load_data(*map(str,paths),30000,*transforms,np.eye(4))
    b = cfg.backbone
    batch = api.registration_collate_fn_stack_mode([d], b.num_stages, b.init_voxel_size,
                                                    b.init_radius, [89,30,43,49,49])
    pred = net(api.to_cuda(batch))
    M = pred['estimated_transform'].cpu().numpy()
    T = np.eye(4,dtype=np.float32)
    T[:3,:3] = M[:3,:3]/d['ref_adjust_scale']*d['src_adjust_scale']
    T[:3,3] = M[:3,3]/d['ref_adjust_scale']+d['ref_center']-T[:3,:3]@d['src_center']
    return T,len(pred['src_corr_points'])


def fine(data, selector, dest, transforms, T):
    api,_,net = data
    tensors = [torch.as_tensor(a,dtype=torch.float32,device='cuda') for a in (*transforms,T,np.eye(4))]
    batch, A, B = selector(str(dest),*tensors)
    pred = net(api.to_cuda(batch))
    delta = pred['estimated_transform'].cpu().numpy()
    print('refinement',A,B,delta.tolist(),len(pred['src_corr_points']),batch['A_depth_range'].tolist(),batch['B_depth_range'].tolist())
    return delta @ T, len(pred['src_corr_points']), A, B, delta


def record(scene,method,seed,M,num,truth,views=None):
    pose = sim3_from_matrix(M)
    if pose.scale<=0 or not np.allclose(pose.matrix(),M,atol=1e-5):
        raise ValueError('Invalid Sim(3) for '+scene)
    e = official_errors(pose,truth)
    ok = e['official_rre_deg']<15 and e['official_rte']<.3 and e['official_rse']<.2
    return dict(pair='scannet_test_'+scene,method=method,seed=seed,correspondences=num,
                selected_views=json.dumps(views),**e,source_threshold_success=int(ok),
                estimated_scale=pose.scale,estimated_rotation=json.dumps(pose.rotation.tolist()),
                estimated_translation=json.dumps(pose.translation.tolist()))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for a in ['repo','weights','root','out']:
        p.add_argument(a,type=Path)
    p.add_argument('--scene')
    p.add_argument('--subset',nargs=3,type=int,metavar=('FIRST','STOP','STEP'),help='0-based half-open scene slice')
    args = p.parse_args()
    repo = args.repo.resolve()
    sys.path.insert(0,str(repo))
    c = load(repo,args.weights,'coarse')
    f = load(repo,args.weights,'fine')
    selector = refine_inputs(f[0])
    payload = np.load(args.root/'test_transformations.npz',allow_pickle=True)['transformations'].item()
    args.out.mkdir(parents=True,exist_ok=True)
    scenes = sorted(payload['ref_transformations_list'])
    if len(scenes)!=82 or (args.scene and args.scene not in scenes):
        p.error('Invalid test set or scene')
    if args.subset:
        scenes = scenes[slice(*args.subset)]
    rows = []
    for i,scene in enumerate([args.scene] if args.scene else scenes,1):
        cache = args.out/(scene+'.json')
        if not cache.exists():
            seed = int.from_bytes(hashlib.sha256(scene.encode()).digest()[:4],'little')
            seed_all(seed)
            paths = [args.root/'test'/scene/side/PLY_SUFFIX for side in ['A','B']]
            frames = [payload[k+'_transformations_list'][scene] for k in ['ref','src']]
            M,n = coarse(c,paths,frames)
            print('coarse',scene,n,M.tolist(),flush=True)
            torch.cuda.empty_cache()
            with tempfile.TemporaryDirectory() as tmp:
                for side,path,frame in zip(['A','B'],paths,frames):
                    export_side(path,Path(tmp)/side,sim3_from_matrix(frame))
                seed_all(seed)
                final,m,A,B,delta = fine(f,selector,Path(tmp),frames,M)
            torch.cuda.empty_cache()
            # Singular increments cannot be composed into a valid similarity.
            invalid = not np.isfinite(delta).all() or np.linalg.det(delta[:3,:3].astype(float))<=0
            if invalid:
                final = M
            truth = sim3_from_matrix(payload['gt_transformations_list'][scene])
            pair = [record(scene,'gaussreg_coarse',seed,M,n,truth),
                    record(scene,'gaussreg_virtual',seed,final,m,truth,[A,B])]
            pair[1].update(invalid_delta=int(invalid),delta=json.dumps(delta.tolist()) if np.isfinite(delta).all() else 'null')
            tmpfile = cache.with_suffix('.tmp')
            tmpfile.write_text(json.dumps(pair,allow_nan=False))
            tmpfile.replace(cache)
        pair = json.loads(cache.read_text())
        rows.extend(pair)
        print(i,scene,[(r['correspondences'],round(r['official_rre_deg'],3)) for r in pair])
    if not args.scene and not args.subset:
        write_rows(args.out/'gaussreg.csv',rows)


if __name__=='__main__':
    main()
