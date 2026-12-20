"""Audit RGB matching on frozen ScanNet pairs and compare the three local pose sets."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
import numpy as np

from gaussalign.descriptors import build_descriptors, mutual_matches, geometric_consistency_filter
from gaussalign.io import load_pair
from experiments.data.input_digest import fingerprint
from experiments.analysis.paired_sweep import load
from experiments.benchmarks.run_suite import SWEEP, extent
from gaussalign.settings import Settings
from experiments.benchmarks.run_scannet_official import write_rows, official_errors
from experiments.views.verify_gaussreg import unpack

CASES = {'rgb_low': SWEEP['rgb_low'], 'full': Settings(), 'rgb_high': SWEEP['rgb_high']}
POSES = {'full': 'components', 'gaussreg_sampled': 'gaussreg_sampled', 'gaussreg_coarse': 'gaussreg'}


def read(folder, name):
    with (folder / (name+'.csv')).open(newline='') as f:
        return list(csv.DictReader(f))


def match(source, target, settings):
    # Standard single branch only. Ground truth is never passed to this routine.
    a, b = build_descriptors(source, target, rgb_weight=settings.rgb)
    i, j, score = mutual_matches(a, b, settings.cap, settings.fallback)
    u, v, _, _ = geometric_consistency_filter(source, target, i, j, score, settings=settings)
    return (i, j), (u, v)


def evaluate(job):
    path, digest, estimates = job
    if fingerprint(path) != digest:
        raise ValueError('Sample mismatch: ' + path.name)
    src, tgt, gt, meta = load_pair(path)
    ds, dt = extent(src.means), extent(tgt.means)
    rows = []
    for case, setting in CASES.items():
        raw, kept = match(src, tgt, setting)
        r = dict(pair=path.stem, variant=case, rgb=setting.rgb, D_S=ds, D_T=dt)
        for label, (i, j) in [('raw',raw), ('kept',kept)]:
            err = np.linalg.norm(gt.apply(src.means[i])-tgt.means[j], axis=1)
            r[label] = len(i)
            r[label+'_within'] = int(np.count_nonzero(err < .035*dt))
        rows.append(r)
    for name, row in estimates.items():
        err = official_errors(unpack(row), gt)
        if not all(np.isclose(v, float(row[k]), atol=1e-5, rtol=1e-6) for k,v in err.items()):
            raise ValueError((path, name, 'errors'))
        ok = err['official_rre_deg']<15 and err['official_rte']<.3 and err['official_rse']<.2
        if int(ok)!=int(row['source_threshold_success']) or int(row['seed'])!=int(meta['seed']):
            raise ValueError((path, name, 'decision or seed'))
    return rows


def summarize(rows, ref):
    samples = {r['pair'] for r in read(ref,'inputs') if r['suite']=='scannet'}
    if len(samples)!=82 or len(rows)!=246:
        raise ValueError('Expected 82 pairs and three weights')
    sweep = load(ref/'scannet_sensitivity.csv', 82, ['full', *SWEEP])
    print('case weight median raw and kept size, median raw and kept fraction, improved/equal/worse, bank successes')
    for case, setting in CASES.items():
        group = [r for r in rows if r['variant']==case]
        outcomes = list(sweep[case].values())
        for batch in (group,outcomes):
            if len(batch)!=82 or {r['pair'] for r in batch}!=samples:
                raise ValueError(case)
        raw, kept = [[int(r[label]) for r in group] for label in ('raw','kept')]
        for r in group:
            if float(r['rgb'])!=setting.rgb or not 0<int(r['kept'])<=min(int(r['raw']),160):
                raise ValueError(r)
            for label in ('raw','kept'):
                if not 0<=int(r[label+'_within'])<=int(r[label]):
                    raise ValueError(r)
        a,b = [np.array([int(r[key+'_within'])/int(r[key]) for r in group]) for key in ('raw','kept')]
        print(case, setting.rgb, median(raw), median(kept), round(median(a),6), round(median(b),6),
              sum(b>a), sum(b==a), sum(b<a), sum(int(r['success']) for r in outcomes))
    estimates = {}
    for name, file in POSES.items():
        group = [r for r in read(ref,file) if r['method']==name]
        if len(group)!=82 or {r['pair'] for r in group}!=samples:
            raise ValueError(name)
        estimates[name] = {r['pair']:r for r in group}
    print('method joint mean errors, median errors, lower/tied/higher errors for GaussAlign relative to row')
    def errors(name):
        return np.array([[float(estimates[name][k][c]) for c in ('official_rre_deg','official_rte','official_rse')]
                         for k in sorted(samples)])
    for name, group in estimates.items():
        e = errors(name)
        joint = np.all(e<[15,.3,.2],axis=1)
        if not np.array_equal(joint,[int(group[k]['source_threshold_success']) for k in sorted(samples)]):
            raise ValueError(name)
        delta = errors('full') - e
        bad = e[:,0] >= 15
        print(name, 'failures by metric', (e >= [15,.3,.2]).sum(axis=0).tolist(),
              'RRE share at or above 15 degrees', round(e[bad,0].sum()/e[:,0].sum(),6))
        print(name, int(joint.sum()), np.mean(e,axis=0).round(6).tolist(), np.median(e,axis=0).round(6).tolist(),
              *(x.sum(axis=0).tolist() for x in (delta<0, delta==0, delta>0)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',type=Path)
    p.add_argument('--pairs',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--workers',type=int,default=1)
    args=p.parse_args()
    if bool(args.pairs)!=bool(args.out):
        p.error('Give both --pairs and --out for a recomputation')
    if not args.pairs:
        summarize(read(args.reference,'matching'),args.reference)
        return
    digests={r['pair']:r['sha256'] for r in read(args.reference,'inputs') if r['suite']=='scannet'}
    estimates={m:{r['pair']:r for r in read(args.reference,file) if r['method']==m} for m,file in POSES.items()}
    jobs=[(args.pairs/(k+'.npz'),digests[k],{m:x[k] for m,x in estimates.items()}) for k in sorted(digests)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows=[r for batch in pool.map(evaluate,jobs) for r in batch]
    summarize(rows,args.reference)
    write_rows(args.out,rows)


if __name__=='__main__':
    main()
