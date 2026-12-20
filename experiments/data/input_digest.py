"""Fingerprint numerical input arrays and seed without serializing local paths or labels."""
import argparse
import csv
import hashlib
from pathlib import Path
import numpy as np


def fingerprint(path):
    digest=hashlib.sha256()
    with np.load(path,allow_pickle=True) as data:
        for side in ('source','target'):
            for field in ('means','covariances','colors','opacities','scales'):
                a=data[side+'_'+field]
                digest.update(str((a.dtype.str,a.shape)).encode())
                digest.update(a.tobytes())
        digest.update(str(int(data['metadata'].item()['seed'])).encode())
    return digest.hexdigest()


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('pairs',type=Path)
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    with args.out.open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['suite','pair','sha256'])
        for suite,count in [('independent',20),('stress',30),('gsa',13),('scannet',82)]:
            paths=sorted(p for p in (args.pairs/suite).glob('*.npz') if not p.name.startswith('.'))
            if len(paths)!=count:
                raise ValueError('Unexpected input count: '+suite)
            for path in paths:
                writer.writerow([suite,path.stem,fingerprint(path)])
