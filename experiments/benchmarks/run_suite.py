"""Evaluate fixed pairs and run parameter sensitivity tests. Use trusted NPZs only."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from gaussalign.io import load_pair
from gaussalign.geometry import registration_errors
from gaussalign.registration import register_gaussian_aware
from gaussalign.settings import Settings
from experiments.benchmarks.run_scannet_official import official_errors

SWEEP = {
    'rgb_low': Settings(rgb=2.0), 'rgb_high': Settings(rgb=3.0),
    'fallback10': Settings(fallback=10), 'cap250': Settings(cap=250),
    'graph15': Settings(graph_steps=15), 'graph_narrow': Settings(graph_width=.20),
    'bound2': Settings(scale_limit=2.0),
    'tight': Settings(inlier=.025), 'loose': Settings(inlier=.045),
    'vote23': Settings(vote_steps=23), 'vote_narrow': Settings(vote_width=.24),
}


def extent(x):
    return np.linalg.norm(np.percentile(x, 95, axis=0) - np.percentile(x, 5, axis=0))


def run(job):
    path, suite, variant = job
    src, tgt, truth, meta = load_pair(path)
    seed = int(meta['seed'])
    if variant in ('half', 'quarter'):
        n = len(src) // (2 if variant == 'half' else 4)
        keep = np.random.default_rng(seed).permutation(len(src))[:n]
        src = src.subset(np.sort(keep))
    estimate, info = register_gaussian_aware(
        src, tgt, seed=seed, use_compatibility=variant != 'no_graph',
        use_hough=variant != 'no_vote', settings=SWEEP.get(variant, Settings()))
    if suite in ('scannet', 'scannet_sensitivity'):
        e = official_errors(estimate, truth)
        r, t, s = (e[k] for k in ('official_rre_deg', 'official_rte', 'official_rse'))
        success = r < 15 and t < .3 and s < .2
    else:
        e = registration_errors(estimate, truth, float(meta['scene_extent']))
        r, t, s = (e[k] for k in ('rre_deg', 'rte', 'rse_percent'))
        success = r < 5 and t < .05 and s < 5
    prior = extent(tgt.means) / max(extent(src.means), 1e-12)
    return dict(pair=path.stem, variant=variant, seed=seed, source_n=len(src), target_n=len(tgt),
                overlap=meta.get('measured_overlap', meta.get('requested_overlap')), s0=prior,
                gt_scale=truth.scale, abs_log_bias=abs(np.log(prior/truth.scale)),
                rre_deg=r, rte=t, rse=s, success=int(success),
                branch=info['selected_hypothesis'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite', choices=['independent','stress','gsa','scannet','sensitivity','scannet_sensitivity'])
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument("--full-only", action="store_true", help="Evaluate the default estimator only")
    args = parser.parse_args()
    paths = sorted(p for p in args.data.glob('*.npz') if not p.name.startswith('.'))
    count = dict(independent=20, stress=30, gsa=13, sensitivity=30, scannet_sensitivity=82, scannet=82)[args.suite]
    if len(paths) != count:
        parser.error(f'Expected {count} NPZ pairs in {args.data}, found {len(paths)}')
    variants = ['full'] + dict(sensitivity=list(SWEEP), scannet_sensitivity=list(SWEEP), independent=['half','quarter'], scannet=['no_graph','no_vote']).get(args.suite, [])
    if args.full_only:
        variants = ["full"]
    evaluate(paths, args.suite, variants, args.out, args.workers)


def evaluate(paths, suite, variants, out, workers):
    """Run each variant on the same ordered pairs, keeping all per-pair errors."""
    jobs = [(p,suite,v) for v in variants for p in paths]
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x', newline='') as f, ProcessPoolExecutor(workers) as pool:
        for i,row in enumerate(pool.map(run,jobs)):
            if i == 0:
                writer = csv.DictWriter(f,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()


if __name__ == '__main__':
    main()
