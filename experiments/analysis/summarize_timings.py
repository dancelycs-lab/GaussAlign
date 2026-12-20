"""Summarize Table VI wall times and check all pair identities and decisions."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

METHODS = ('icp', 'geometry_ransac', 'fpfh_ransac', 'shot', 'fcgf',
           'teaser_fpfh', 'turbo', 'teaser_gaussian', 'mac', 'turbo_gaussian',
           'dual', 'gaussreg_sampled', 'splatreg', 'ours')
REFERENCE = Path(__file__).resolve().parents[2] / 'reference'


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def collect(runs, splatreg):
    for name in METHODS:
        if name == 'splatreg':
            for r in read(splatreg):
                yield dict(pair=r['pair'], method=r['method'], seed=r['seed'],
                           seconds=r['runtime_seconds'], rre_deg=r['official_rre_deg'],
                           rte=r['official_rte'], rse=r['official_rse'],
                           success=r['source_threshold_success'], protocol='concurrent_cpu_api')
        else:
            for r in read(runs / (name + '.csv')):
                if r['method'] != name:
                    raise ValueError('Mislabeled time in ' + name)
                yield dict(r, protocol='single_pair')


def summarize(rows):
    pairs = sorted(r['pair'] for r in read(REFERENCE / 'inputs.csv') if r['suite'] == 'scannet')
    if len(set(pairs)) != 82 or len(rows) != 82 * len(METHODS):
        raise ValueError('Expected 14 complete sets of 82 pairs')
    seeds = {}
    for name in METHODS:
        group = sorted((r for r in rows if r['method'] == name), key=lambda r: r['pair'])
        if [r['pair'] for r in group] != pairs:
            raise ValueError('Duplicate, missing or unknown pairs for ' + name)
        protocol = 'concurrent_cpu_api' if name == 'splatreg' else 'single_pair'
        data = np.array([[float(r[k]) for k in ('seconds', 'rre_deg', 'rte', 'rse')] for r in group])
        t = data[:, 0]
        if not np.isfinite(data).all() or (t <= 0).any() or (data[:, 1:] < 0).any():
            raise ValueError('Invalid observation for ' + name)
        decisions = (data[:, 1:] < [15., .3, .2]).all(axis=1).astype(int)
        ref = 'original' if name in METHODS[:3] + ('ours',) else name
        archived = {r['pair']: int(r['source_threshold_success'])
                    for r in read(REFERENCE / (ref + '.csv')) if r['method'] == name}
        for r, decision in zip(group, decisions):
            if (r['protocol'] != protocol or int(r['success']) != decision or
                    seeds.setdefault(r['pair'], int(r['seed'])) != int(r['seed'])):
                raise ValueError('Inconsistent metadata or decision for ' + name + ' ' + r['pair'])
        differences = sum(d != archived[p] for p, d in zip(pairs, decisions))
        if name == 'ours':
            samples = np.random.default_rng(42).choice(t, (10000, len(t))).mean(axis=1)
            lo, hi = np.quantile(samples, [.025, .975])
            print(f'GaussAlign mean 95% bootstrap CI [{lo:.6f}, {hi:.6f}] s', file=sys.stderr)
        yield dict(method=name, pairs=len(t), mean_s=f'{t.mean():.9f}', median_s=f'{np.median(t):.9f}',
                   time_table_s=f'{t.mean():.3f}', successes=decisions.sum(),
                   changed_decisions=differences, protocol=protocol)


def write(stream, rows):
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, help='Folder with 13 time_scannet.py outputs')
    parser.add_argument('--splatreg', type=Path, help='Concurrent SplatReg per_pair.csv from the same host')
    parser.add_argument('--save', type=Path, help='Save the combined per-pair file')
    args = parser.parse_args()
    if bool(args.runs) != bool(args.splatreg):
        parser.error('Provide both --runs and --splatreg, or omit both for the archived timings')
    data = (list(collect(args.runs, args.splatreg)) if args.runs
            else read(REFERENCE / 'timings.csv'))
    result = list(summarize(data))
    if args.save:
        with args.save.open('x', newline='') as f:
            write(f, data)
    write(sys.stdout, result)
