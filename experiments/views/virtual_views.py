"""Map-only RGB-D comparison on full ScanNet-GSReg PLYs, independent of GaussReg."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from gsplat import rasterization
from plyfile import PlyData
from scipy.spatial.transform import Rotation

from experiments.data.build_scannet_official_benchmark import PLY_SUFFIX, sim3_from_matrix
from gaussalign.geometry import Sim3, weighted_umeyama
from experiments.benchmarks.run_scannet_official import official_errors, write_rows

SIZE = 512
F = 0.45 * SIZE
AXES = np.concatenate([np.eye(3), -np.eye(3)])


def cameras(center, extent):
    """Return camera-to-world poses, with the six central views first."""
    poses = []
    for shift in np.vstack([np.zeros(3), AXES]):
        for z in AXES:
            x = np.cross(np.eye(3)[np.argmin(abs(z))], z)
            R = np.stack((x, np.cross(z, x), z), axis=1)
            poses.append((R, center + 0.08 * extent * shift))
    return poses


def tensor(x):
    return torch.as_tensor(np.ascontiguousarray(x), device='cuda', dtype=torch.float32)


def primitives(path, transform):
    data = PlyData.read(str(path))['vertex']
    def fields(names):
        return np.stack([data[k] for k in names], axis=1)
    xyz = transform.apply(fields('xyz'))
    q = fields(['rot_%d' % i for i in range(4)])
    # PLY quaternions use wxyz. Rotate covariance axes into the test frame.
    w, v = q[:, :1], q[:, 1:]
    a = Rotation.from_matrix(transform.rotation).as_quat()
    q = np.column_stack([a[3]*w[:, 0] - v@a[:3], a[3]*v + w*a[:3] + np.cross(a[:3], v)])
    scales = fields(['scale_%d' % i for i in range(3)])
    dc = fields(['f_dc_%d' % i for i in range(3)])
    params = (tensor(xyz), torch.nn.functional.normalize(tensor(q), dim=1),
              tensor(scales).exp()*transform.scale, tensor(data['opacity'].copy()).sigmoid(),
              (0.5 + 0.28209479177387814*tensor(dc)).clamp(0, 1))
    lo, center, hi = np.percentile(xyz, [5, 50, 95], axis=0)
    return params, center, np.linalg.norm(hi-lo)


def lift(uv, depth, R, origin):
    local = np.column_stack([((uv+0.5)-SIZE/2)/F, np.ones(len(uv))])
    return (local*depth[:, None]) @ R.T + origin


def features(path, transform):
    params, center, extent = primitives(path, transform)
    poses = cameras(center, extent)
    K = tensor([[F, 0, SIZE/2], [0, F, SIZE/2], [0, 0, 1]])
    sift = cv2.SIFT_create(nfeatures=480, contrastThreshold=0.02)
    xyz, desc, views = [], [], []
    for start in range(0, len(poses), 6):
        batch = poses[start:start+6]
        M = np.repeat(np.eye(4)[None], len(batch), axis=0)
        for m, (R, t) in zip(M, batch):
            m[:3, :3], m[:3, 3] = R.T, -R.T @ t
        colors, alpha, _ = rasterization(*params, tensor(M), K.repeat(len(batch), 1, 1),
            SIZE, SIZE, near_plane=0.01*extent, far_plane=3*extent, render_mode='RGB+ED')
        gray = (colors[..., :3] @ tensor([0.299, 0.587, 0.114])*255).round().clamp(0,255).byte().cpu().numpy()
        depth = colors[..., 3].cpu().numpy()
        mask = (alpha[..., 0] > 0.8).byte().cpu().numpy()
        for j, (R, t) in enumerate(batch):
            kp, d = sift.detectAndCompute(gray[j], mask[j])
            if not kp:
                continue
            uv = np.array([k.pt for k in kp])
            u, v = np.clip(np.rint(uv).astype(int), 0, SIZE-1).T
            z = depth[j, v, u]
            valid = (z > 0.01*extent) & (z < 3*extent) & (mask[j, v, u] > 0)
            xyz.append(lift(uv[valid], z[valid], R, t))
            d = d[valid]
            desc.append(np.sqrt(d/np.maximum(d.sum(axis=1, keepdims=True), 1)))
            views.extend([start+j]*len(d))
    return (np.vstack(xyz) if xyz else np.empty((0, 3)),
            tensor(np.vstack(desc) if desc else np.empty((0, 128))), np.array(views), extent)


def match(a, b, n):
    X, A, ia, ds = a
    Y, B, ib, dt = b
    A, B = A[:int((ia<n).sum())], B[:int((ib<n).sum())]
    if min(len(A), len(B)) < 2:
        return X[:0], Y[:0]
    # Mutual nearest neighbors ranked by the source-side squared distance ratio.
    similarity = A @ B.T
    best, ind = similarity.topk(2, dim=1)
    i = torch.where(similarity.argmax(0)[ind[:,0]] == torch.arange(len(A),device='cuda'))[0]
    ratio = (1-best[i,0]).clamp_min(0)/(1-best[i,1]).clamp_min(1e-6)
    i = i[ratio.argsort(stable=True)]
    x, y = X[i.cpu().numpy()], Y[ind[i,0].cpu().numpy()]
    # Discard duplicate locations from neighboring views and repeated SIFT orientations.
    keep = set(range(len(x)))
    for pts, D in [(x, ds), (y, dt)]:
        keep.intersection_update(np.unique(np.floor(pts/(0.003*D)), axis=0, return_index=True)[1])
    idx = np.array(sorted(keep)[:800], dtype=int)
    return x[idx], y[idx]


def consensus(x, y, extent, seed, bounded=False):
    if len(x) < 3:
        return Sim3.identity(), 0
    rng = np.random.default_rng(seed)
    ids = np.vstack([rng.integers(min(limit, len(x)), size=(8192,3)) for limit in [32,100,300,800]])
    X, Y = x[ids], y[ids]
    mx, my = X.mean(1), Y.mean(1)
    X, Y = X-mx[:,None], Y-my[:,None]
    U, s, V = np.linalg.svd(Y.transpose(0,2,1) @ X)
    U[:,:,2] *= np.sign(np.linalg.det(U@V))[:,None]
    R = U@V
    scale = s[:,:2].sum(1) / np.maximum((X**2).sum((1,2)), 1e-15)
    ok = (s[:,1] > 1e-6*s[:,0]) & (scale > 0)
    if bounded:
        ok &= (scale >= 0.4) & (scale <= 2.5)
    if not ok.any():
        return Sim3.identity(), 0
    R, scale = R[ok], scale[ok]
    T = my[ok] - scale[:,None]*np.einsum('nij,nj->ni',R,mx[ok])
    tol = 0.015*extent
    xx, yy = tensor(x), tensor(y)
    scores = []
    for start in range(0,len(R),2048):
        sl = slice(start,start+2048)
        delta = xx @ tensor(scale[sl,None,None]*R[sl]).transpose(1,2) + tensor(T[sl])[:,None] - yy
        scores.append((1-(delta**2).sum(-1)/tol**2).clamp_min(0).sum(1))
    k = int(torch.cat(scores).argmax())
    pose = Sim3(scale[k], R[k], T[k])
    for _ in range(3):
        good = np.linalg.norm(pose.apply(x)-y,axis=1) < tol
        if good.sum() < 3:
            break
        pose = weighted_umeyama(x[good], y[good])
    return pose, int((np.linalg.norm(pose.apply(x)-y,axis=1) < tol).sum())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--bounded', action='store_true', help='Use the GaussAlign proposal scale bounds')
    args = parser.parse_args()
    tag = 'bounded' if args.bounded else 'virtual'
    cv2.setNumThreads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    payload = np.load(args.root/'test_transformations.npz',allow_pickle=True)['transformations'].item()
    scenes = sorted(payload['src_transformations_list'])
    if len(scenes) != 82:
        parser.error('Expected 82 scenes')
    args.out.mkdir(exist_ok=True,parents=True)
    rows = []
    for i, scene in enumerate(scenes):
        path = args.out/(tag+'_'+scene+'.json') if args.bounded else args.out/(scene+'.json')
        if not path.exists():
            seed = int.from_bytes(hashlib.sha256(scene.encode()).digest()[:4], 'little')
            def side(label, key):
                transform = sim3_from_matrix(payload[key+'_transformations_list'][scene])
                return features(args.root/'test'/scene/label/PLY_SUFFIX, transform)
            a, b = side('B','src'), side('A','ref')
            pair = []
            for n in [6,42]:
                x, y = match(a, b, n)
                pose, count = consensus(x, y, b[-1], seed, args.bounded)
                gt = sim3_from_matrix(payload['gt_transformations_list'][scene])
                e = official_errors(pose, gt)
                ok = e['official_rre_deg']<15 and e['official_rte']<.3 and e['official_rse']<.2
                pair.append(dict(pair='scannet_test_'+scene, method=tag+str(n), seed=seed,
                    matches=len(x),inliers=count, **e, source_threshold_success=int(ok),
                    estimated_scale=float(pose.scale), estimated_rotation=json.dumps(pose.rotation.tolist()),
                    estimated_translation=json.dumps(pose.translation.tolist())))
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(pair,allow_nan=False))
            tmp.replace(path)
        rows.extend(json.loads(path.read_text()))
        print(i+1,scene,flush=True)
    write_rows(args.out/(tag+'.csv'),rows)


if __name__ == '__main__':
    main()
