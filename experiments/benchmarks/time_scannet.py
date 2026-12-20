"""Measure single-pair registration latency for Table VI on the archived ScanNet inputs."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from gaussalign.io import load_pair
from experiments.benchmarks.run_scannet_official import official_errors, run_method

BUILTIN = ('icp', 'geometry_ransac', 'fpfh_ransac', 'ours')


def prepare(name, args):
    if name in BUILTIN:
        return lambda src, tgt, seed: run_method(name, src, tgt, seed)[0]
    if name == 'shot':
        from experiments.baselines.compare_shot import descriptor, register_geometry_ransac

        def shot(src, tgt, seed):
            features = [descriptor(c.means, args.bin_dir / 'shot') for c in (src, tgt)]
            return register_geometry_ransac(src, tgt, seed=seed, external_descriptors=features)[0]
        return shot
    return additional(name, args)


def additional(name, args):
    if name in ('teaser_gaussian', 'teaser_fpfh'):
        from experiments.baselines.compare_teaser import estimate_pose
        kind = name.split('_')[1]
        return lambda src, tgt, seed: estimate_pose(src, tgt, kind)[0]

    import torch
    if name in ('mac', 'dual'):
        from experiments.baselines.compare_consensus import build_descriptors, mutual_matches, dual, mac

        def consensus(src, tgt, seed):
            i, j, scores = mutual_matches(*build_descriptors(src, tgt))
            x, y = src.means, tgt.means
            if name == 'mac':
                torch.manual_seed(seed)
                return mac(x, y, i, j)[0]
            return dual(args.bin_dir / 'dual', x, y, i, j, scores, seed)[0]
        return consensus

    if name == 'gaussreg_sampled':
        import sys
        from experiments.baselines.gaussreg_sampled import load, predict_sampled, seed_all
        from experiments.views.gaussreg_virtual import sim3_from_matrix
        repo = args.gaussreg.resolve()
        sys.path.insert(0, str(repo))
        net = load(repo, args.weights, 'coarse')

        @torch.no_grad()
        def gaussreg(src, tgt, seed):
            transform, _ = predict_sampled(net, src, tgt)
            return sim3_from_matrix(transform)
        gaussreg.synchronize = torch.cuda.synchronize
        gaussreg.seed = seed_all
        return gaussreg

    if name in ('fcgf', 'turbo', 'turbo_gaussian'):
        from experiments.baselines.compare_fcgf import feature_map, load_network, turbo_fit, turbo_solver
        from experiments.baselines.turbo_gaussian import gaussian_maps
        from gaussalign.registration import register_geometry_ransac
        torch.manual_seed(20260914)
        if name != 'turbo_gaussian':
            net, extract = load_network(args.fcgf)
        if name != 'fcgf':
            solver = turbo_solver()

        @torch.inference_mode()
        def gpu(src, tgt, seed):
            if name == 'turbo_gaussian':
                maps = gaussian_maps(src, tgt)
            else:
                maps = [feature_map(x, net, extract) for x in (src, tgt)]
            if name == 'fcgf':
                return register_geometry_ransac(src, tgt, seed=seed,
                                                external_descriptors=[x[1] for x in maps])[0]
            return turbo_fit(src, tgt, maps, solver)[0]
        gpu.synchronize = torch.cuda.synchronize
        return gpu
    raise ValueError('Unknown method: ' + name)


def benchmark(name, args, paths):
    align = prepare(name, args)
    sync = getattr(align, 'synchronize', lambda: None)
    with (args.out / (name + '.csv')).open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['pair', 'method', 'seed', 'seconds', 'rre_deg', 'rte', 'rse', 'success'])
        times = []
        for i, path in enumerate([paths[0]] + paths):
            src, tgt, truth, meta = load_pair(path)
            seed = int(meta['seed'])
            assert len(src.means) == len(tgt.means) == 4500
            if hasattr(align, 'seed'):
                align.seed(seed)
            sync()
            start = perf_counter()
            pose = align(src, tgt, seed)
            sync()
            elapsed = perf_counter() - start
            if not i:
                print(name, 'warm-up', round(elapsed, 4), flush=True)
                continue
            e = official_errors(pose, truth)
            errors = [e[k] for k in ('official_rre_deg', 'official_rte', 'official_rse')]
            if not np.isfinite(errors).all():
                raise ValueError(path)
            success = int(all(v < limit for v, limit in zip(errors, (15, .3, .2))))
            writer.writerow([path.stem, name, seed, elapsed, *errors, success])
            stream.flush()
            times.append(elapsed)
            if i % 10 == 0 or i == len(paths):
                print(name, i, 'mean seconds', np.mean(times), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pairs', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('methods', nargs='+')
    parser.add_argument('--bin-dir', type=Path)
    parser.add_argument('--fcgf', type=Path)
    parser.add_argument('--gaussreg', type=Path)
    parser.add_argument('--weights', type=Path)
    args = parser.parse_args()
    paths = sorted(args.pairs.glob('scannet_test_*.npz'))
    if len(paths) != 82:
        parser.error('Expected 82 archived test pairs')
    args.out.mkdir(exist_ok=True, parents=True)
    for name in args.methods:
        benchmark(name, args, paths)


if __name__ == '__main__':
    main()
