"""SplatReg v1.4.0 features/low on the same Gaussian samples, scored after fitting."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
from gaussalign.io import load_pair
from experiments.benchmarks.run_scannet_official import official_errors, write_rows
from experiments.baselines.splatreg_adapter import run_splatreg


def evaluate(job):
    path, dest = job
    record = dest / (path.stem + '.json')
    if record.exists():
        return json.loads(record.read_text())
    import torch
    import splatreg
    if splatreg.__version__ != '1.4.0':
        raise ValueError('Expected SplatReg 1.4.0')
    src, tgt, gt, metadata = load_pair(path)
    seed = int(metadata['seed'])
    torch.manual_seed(seed)
    np.random.seed(seed)
    estimate, info = run_splatreg(src, tgt, 'features', 'cpu')
    e = official_errors(estimate, gt)
    if not np.isfinite(list(e.values())).all():
        raise ValueError('nonfinite estimate: ' + path.stem)
    success = e['official_rre_deg'] < 15 and e['official_rte'] < .3 and e['official_rse'] < .2
    row = dict(pair=path.stem, method='splatreg', seed=seed, **e,
               source_threshold_success=int(success), **info, estimated_scale=estimate.scale,
               estimated_rotation=json.dumps(estimate.rotation.tolist()),
               estimated_translation=json.dumps(estimate.translation.tolist()))
    tmp = record.with_suffix('.tmp')
    tmp.write_text(json.dumps(row))
    tmp.replace(record)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('pairs', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--workers', type=int, default=1)
    args = p.parse_args()
    paths = sorted(args.pairs.glob('scannet_test_*.npz'))
    if len(paths) != 82:
        p.error('Expected all 82 official pairs')
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(evaluate, [(path,args.out) for path in paths]))
    write_rows(args.out/'per_pair.csv', rows)


if __name__ == '__main__':
    main()
