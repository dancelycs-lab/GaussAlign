"""Prepare synthetic views for the GaussReg refine branch. Does not run either network."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from experiments.views.virtual_views import SIZE, F, PLY_SUFFIX, primitives, cameras, tensor, rasterization, sim3_from_matrix


@torch.inference_mode()
def export_side(path, dest, transform, rig=None):
    params, center, extent = primitives(path, transform)
    poses = cameras(center, extent) if rig is None else rig
    K = tensor([[F,0,SIZE/2],[0,F,SIZE/2],[0,0,1]])
    out = dest/'output'
    depthdir = out/'train/ours_10000/render_depths'
    depthdir.mkdir(parents=True, exist_ok=False)
    images = dest/'images'
    images.mkdir()
    depths = np.empty((len(poses),SIZE,SIZE), dtype=np.float32)
    metadata = []
    for start in range(0,len(poses),6):
        M = np.repeat(np.eye(4)[None],6,axis=0)
        for m,(R,t) in zip(M,poses[start:start+6]):
            m[:3,:3], m[:3,3] = R.T,-R.T@t
        rgba, _, _ = rasterization(*params, tensor(M), K.repeat(6,1,1), SIZE, SIZE,
            near_plane=.01*extent,far_plane=3*extent,render_mode='RGB+ED')
        rgb = (rgba[:,:,:,:3]*255).round().clamp(0,255).byte().cpu().numpy()
        # The external loader applies the benchmark transformations to camera
        # extrinsics itself. Store native camera centers, axes and depth units.
        depths[start:start+6] = rgba[...,3].cpu().numpy()/transform.scale
        for j,(R,t) in enumerate(poses[start:start+6]):
            i = start+j
            native_R = transform.rotation.T @ R
            native_t = transform.inverse().apply(t)
            if not np.allclose(transform.apply(native_t),t) or not np.allclose(transform.rotation@native_R,R):
                raise ValueError('Pose round trip failed')
            metadata.append(dict(id=i,img_name=str(i),rotation=native_R.tolist(),position=native_t.tolist(),
                                 width=SIZE,height=SIZE,fx=F,fy=F))
            if not cv2.imwrite(str(images/f'{i}.jpg'),rgb[j,:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,98]):
                raise OSError('Could not write RGB image')
    if not np.isfinite(depths).all():
        raise ValueError('Nonfinite depth')
    np.save(depthdir/'depths.npy',depths)
    (out/'cameras.json').write_text(json.dumps(metadata,indent=2))
    return poses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('scene')
    args = parser.parse_args()
    payload = np.load(args.root/'test_transformations.npz',allow_pickle=True)['transformations'].item()
    if args.scene not in payload['src_transformations_list']:
        parser.error('Scene is not in the official test set')
    for label,key in [('A','ref'),('B','src')]:
        side = Path('test')/args.scene/label
        transform = sim3_from_matrix(payload[key+'_transformations_list'][args.scene])
        export_side(args.root/side/PLY_SUFFIX,args.dest/side,transform)
        print('Exported 42 synthetic RGB-D views:',side)


if __name__=='__main__':
    main()
