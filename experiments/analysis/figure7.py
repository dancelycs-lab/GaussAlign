"""Draw the three fixed ScanNet cases in a common target frame."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from gaussalign.geometry import Sim3
from gaussalign.io import load_pair
from experiments.benchmarks.run_scannet_official import official_errors


def load_results(directory, virtual=False):
    by_id={}
    files = ('original','shot','fcgf','teaser_fpfh','teaser_gaussian',
                 'mac','turbo_gaussian','dual','splatreg')
    if virtual:
        files = ('original','virtual','gaussreg','shared')
    for name in files:
        with (directory/(name+'.csv')).open(newline='') as f:
            for row in csv.DictReader(f):
                by_id[row['pair'],row['method']]=Sim3(float(row['estimated_scale']),
                    np.array(json.loads(row['estimated_rotation'])),
                    np.array(json.loads(row['estimated_translation'])))
    return by_id


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('pairs',type=Path)
    p.add_argument('results',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--virtual',action='store_true')
    args=p.parse_args()
    by_id=load_results(args.results,args.virtual)
    layout=[
        [('before','Before'),('fpfh_ransac','FPFH'),('shot','SHOT'),('fcgf','FCGF'),
         ('teaser_fpfh','FPFH + T++'),('teaser_gaussian','G + T++')],
        [('mac','G + MAC'),('turbo_gaussian','G + Turbo'),('dual','G + Dual'),
         ('splatreg','SplatReg'),('ours','GaussAlign'),('truth','Ground truth')]]
    if args.virtual:
        layout=[[('virtual42','RootSIFT (42)'),('gaussreg_coarse','Coarse'),
                 ('gaussreg_virtual','Independent'),('gaussreg_shared','Shared'),
                 ('ours','GaussAlign'),('truth','Ground truth')]]
    family = 'Times New Roman'
    if not any(f.name == family for f in font_manager.fontManager.ttflist):
        for path in font_manager.findSystemFonts():
            if Path(path).stem.lower().startswith('times'):
                font_manager.fontManager.addfont(path)
    # The standalone package does not distribute proprietary font files.
    if not any(f.name == family for f in font_manager.fontManager.ttflist):
        import warnings
        warnings.warn('Times New Roman is unavailable. Using a serif fallback for the plot.')
        family = 'serif'
    plt.rcParams.update({'font.family':family,'pdf.fonttype':42})
    ratio=0.55 if args.virtual else 1.0
    fig=plt.figure(figsize=(12,12.6*ratio),facecolor='white')
    for b,(scene,label) in enumerate([('0761','Median success'),('0764','Hardest success'),('0723','Closest failure')]):
        pair='scannet_test_scene'+scene+'_00'
        src,tgt,truth,meta=load_pair(args.pairs/(pair+'.npz'))
        by_id[pair,'truth']=truth
        by_id[pair,'before']=Sim3.identity()
        rng=np.random.default_rng(int(meta['seed']))
        x=src.means[rng.choice(len(src),2300,replace=False)]
        y=tgt.means[rng.choice(len(tgt),2300,replace=False)]
        bounds=np.percentile(tgt.means[:,[0,2]],[.5,99.5],axis=0)
        center=bounds.mean(axis=0)
        radius=np.ptp(bounds,axis=0).max()*.58
        top=(.966 if args.virtual else .986)-b*.33
        fig.text(.012,top,f'({chr(97+b)})  {label}    /    scene{scene}_00    /    {meta["measured_overlap"]:.1%} overlap',
                 ha='left',va='center',fontsize=14,weight='bold')
        if b==0:
            fig.text(.986,top,'Target  ○      Source  ×       RRE (°)  /  RTE  /  RSE',ha='right',va='center',fontsize=12.2)
        for row,entries in enumerate(layout):
            for col,(key,title) in enumerate(entries):
                ax=fig.add_axes([.012+col*.164,top-(.145+row*.149)/ratio,.155,.109/ratio])
                pose=by_id[pair,key]
                z=pose.apply(x)
                ax.scatter(y[:,0],y[:,2],s=1.9,c='#246da5',alpha=.56,linewidths=0,rasterized=True)
                ax.scatter(z[:,0],z[:,2],s=3.4,c='#c23d20',alpha=.67,marker='x',linewidths=.4,rasterized=True)
                ax.set(xlim=(center[0]-radius*.155*12/(.109*12.6),center[0]+radius*.155*12/(.109*12.6)),ylim=(center[1]-radius,center[1]+radius),xticks=[],yticks=[])
                ax.set_aspect('equal',adjustable='box')
                ax.set_title(title,fontsize=12.5,pad=2,fontweight='bold' if key=='ours' else 'normal')
                for spine in ax.spines.values():
                    spine.set_color('#b3bec7')
                if key not in ('before','truth'):
                    e=official_errors(pose,truth)
                    r,t,s=e['official_rre_deg'],e['official_rte'],e['official_rse']
                    if args.virtual and t>=100:
                        ax.set_xlabel(f'{r:.2f} / {t:.1f} / {s:.3f}',fontsize=11.1,labelpad=2)
                        continue
                    ax.set_xlabel(f'{r:.2f} / {t:.3f} / {s:.3f}',fontsize=12.1,labelpad=2)
    fig.savefig(args.output,dpi=320,bbox_inches='tight',pad_inches=.025)


if __name__=='__main__':
    main()
