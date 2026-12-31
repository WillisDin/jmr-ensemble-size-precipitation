#!/usr/bin/env python3
"""Write station-level thresholds and training sample sizes for the final designs."""
from csg import COUNTRIES,historical,limits,np,Path,argparse
from fit import write


def collect(root,mask,direct=False,drop29=False,knmi=None):
    rows=[]
    ids=[]
    for country in COUNTRIES:
        with np.load(root/'evidence'/(country+'_steps24_48.npz'),allow_pickle=False) as z:
            ids.extend(z['station_id'].tolist())
    for h in (24,48):
        rules=('drop29',) if drop29 else (('report','explicit6') if direct else ('original','screen','rmi'))
        for rule in (('joint',) if knmi else rules):
            selection='drop29' if drop29 else ((mask,rule) if direct else (mask if rule=='rmi' else None))
            dates,x,y,countries=historical(root,h,(mask,rule,knmi) if knmi else selection)
            u=limits(y,np.ones(len(y),dtype=bool),rule)
            for j,(c,v,st) in enumerate(zip(countries,u,ids)):
                rows.append(dict(lead=h,rule=rule,index=j,country=COUNTRIES[c],station_id=st,
                                 q95_mm=v if np.isfinite(v) else '',train_records=np.isfinite(y[:,j]).sum(),
                                 used=bool(np.isfinite(v))))
    return rows


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path);ap.add_argument('mask',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--direct',action='store_true',help='Use record_mask.csv.gz in place of the metadata file')
    ap.add_argument('--drop29',action='store_true',help='Ignore mask and remove all 29 stations')
    ap.add_argument('--knmi',type=Path,help='Use the Dutch replacement table and direct reports')
    args=ap.parse_args()
    name='drop29_thresholds.csv' if args.drop29 else ('direct_thresholds.csv' if args.direct else 'thresholds.csv')
    if args.knmi:
        name='joint_thresholds.csv'
    write(args.output/name,collect(args.root,args.mask,args.direct,args.drop29,args.knmi))
