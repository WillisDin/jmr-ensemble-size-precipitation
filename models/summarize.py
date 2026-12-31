#!/usr/bin/env python3
"""Make a compact result index from verified model tables."""
from csg import np, argparse, Path, check
from fit import write
from verify import get
import pandas as pd


def collect(folder,joint):
    audits=pd.read_csv(folder/('joint_audit.csv' if joint else 'audit.csv'))
    rows=[]
    for r in audits.itertuples():
        h,rule=r.lead,r.rule
        cv=get(folder,rule,h,'cv_choices')
        top=cv.sort_values('cv_mean').iloc[0]
        best=cv[cv.selected].iloc[0]
        row=dict(lead=h,rule=rule,stations=r.n_stations,n_train=r.training,n_test=r.testing,
                 min_loss_lambda=top.penalty,selected_lambda=r.selected_lambda,cv_gap_pct=best.rel_gap_pct)
        c=get(folder,rule,h,'contrasts')
        for label,name in [('M2_vs_adjusted','base'),('M2_vs_empirical','empirical'),
                           ('pooled_vs_M2','pooled'),('M2_vs_adjusted_omit_Aug10_11','omit'),
                           ('unchanged5_vs_11','reduction'),('matched5_vs_unchanged5','adaptation'),
                           ('matched5_vs_11','residual')]:
            for metric in ['twcrps','crps']:
                a=c[(c.contrast==label)&(c.score==metric)]
                check(len(a)==1,'Missing contrast')
                z=a.iloc[0]
                row.update({f'{name}_{metric}_mm':z.delta_mm,f'{name}_{metric}_lo':z.ci025,
                            f'{name}_{metric}_hi':z.ci975})
        for metric in ['twcrps','crps']:
            s=c[(c.score==metric)&c.contrast.str.startswith('matched_seed_')]
            check(len(s)==3,'Missing seed')
            row.update({f'adaptation_{metric}_min':s.delta_mm.min(),f'adaptation_{metric}_max':s.delta_mm.max()})
        ranks=get(folder,rule,h,'rank')
        for b,z in [('original_unrestricted','unrestricted'),('control10','control')]:
            for rule_col,tag in [('all','all'),('omit_Aug10_11','omit')]:
                a=ranks[(ranks.design==b)&(ranks['sample']==rule_col)&(ranks.convention=='adj')]
                check(len(a)==1,'Missing rank')
                v=a.iloc[0]
                row.update({f'{z}_{tag}_flips':v.reversals,f'{z}_{tag}_mean_mm':v.mean_subset_delta,
                            f'{z}_{tag}_shift_mm':v.mean_shift,f'{z}_{tag}_mcse':v.draw_mcse})
        rows.append(row)
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path);parser.add_argument('--joint',action='store_true')
    args=parser.parse_args()
    write(args.folder/('joint_overview.csv' if args.joint else 'overview.csv'),collect(args.folder,args.joint))
