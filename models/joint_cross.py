#!/usr/bin/env python3
"""Verify the matched Netherlands sensitivity with an observed-amount decomposition."""
from csg import (np,Path,check,argparse,joint_panel,covered_panel,split,normalize,predict,crps)
from fit import write
from score import Boot,raw,parameters
import pandas as pd


def run(root,mask,knmi,out,h,counts):
    base=covered_panel(root,h,mask,'report',test=True)
    joint_panel(root,h,mask,knmi,test=False,counts=counts)
    new=joint_panel(root,h,mask,knmi,test=True,counts=counts)
    use=np.ones(len(base[0]),bool)
    def threshold(filename,rule):
        f=pd.read_csv(out/filename)
        return f[(f.lead==h)&(f.rule==rule)].sort_values('index').q95_mm.to_numpy()
    before=split(base,use,threshold('direct_thresholds.csv','report'))
    after=split(new,use,threshold('joint_thresholds.csv','joint'))
    check(np.array_equal(before[5],after[5]) and np.array_equal(before[6],after[6]),"Changed validation keys")
    p=parameters(out,h,'report')['M2',0]
    q=parameters(out,h,'joint')['M2',0]
    boot=Boot(before,base[0])
    def at(model,source,obs,u):
        k,t,d,_,_=predict(model,normalize(source))
        scale=np.maximum(1,source[2])
        norm=d*scale+u
        z=np.maximum(obs-u,0)/norm
        tail=crps(k,t*scale/norm,1.,z,np.flatnonzero(z))*norm
        return tail-raw(source[0],obs,u)[0,:,0]
    a=at(p,before,before[1],before[2])
    b=at(p,before,after[1],before[2])
    c=at(p,before,after[1],after[2])
    d=at(q,after,after[1],after[2])
    rows=[]
    for scope,keep in [('all',np.ones(len(a),bool)),('Dutch',before[3]==4),('elsewhere',before[3]!=4)]:
        for key,v in dict(report=a,joint=d,observation=b-a,threshold=c-b,forecast=d-c,net=d-a).items():
            low,high=boot.interval(v,keep)
            rows.append(dict(lead=h,scope=scope,n=int(keep.sum()),term=key,
                             mean_mm=v[keep].mean(),ci025=low,ci975=high))
    return rows


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path);ap.add_argument('mask',type=Path)
    ap.add_argument('knmi',type=Path);ap.add_argument('output',type=Path)
    args=ap.parse_args()
    counts=[]
    rows=[row for h in (24,48) for row in run(args.root,args.mask,args.knmi,args.output,h,counts)]
    stations=pd.read_csv(args.output/'joint_thresholds.csv')
    good={(r.lead,r.station_id) for r in stations.itertuples()
          if r.country=='netherlands' and np.isfinite(r.q95_mm)}
    for row in counts:
        row['eligible_here']=(row['lead'],row['station_id']) in good
    write(args.output/'joint_counts.csv',counts)
    groups=[]
    for (h,period),sub in pd.DataFrame(counts).groupby(['lead','period']):
        for label,part in [('source',sub),('eligible',sub[sub.eligible_here])]:
            touched=part[part.changed_clipped>0]
            groups.append(dict(lead=h,period=period,scope=label,
                 stations=int((part.available>0).sum()),n=part.available.sum(),matched=part.matched.sum(),
                 stations_matched=int((part.matched>0).sum()),
                 unmatched=(part.available-part.matched).sum(),changed_raw=part.changed_raw.sum(),
                 changed_clipped=part.changed_clipped.sum(),stations_changed=len(touched),
                 mean_increment_changed_mm=(touched.mean_difference_mm*touched.matched).sum()/touched.changed_clipped.sum()))
    write(args.output/'joint_coverage.csv',groups)
    write(args.output/'joint_crossed_targets.csv',rows)
