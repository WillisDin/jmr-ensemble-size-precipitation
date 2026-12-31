#!/usr/bin/env python3
"""Separate changes in case membership, scoring thresholds, model fitting and shrinkage."""
from csg import (np, Path, check, argparse, historical, read, limits, split, normalize, short,
                 pilot, curvature, solve, predict, crps, covered_panel)
from fit import write
from score import Boot,raw,parameters
from concurrent.futures import ProcessPoolExecutor


def run(job):
    root,mask,out,h,rule=job
    hist=historical(root,h,(mask,rule))
    original=historical(root,h)
    tr=np.ones(len(hist[0]),bool)
    uold=limits(original[2],tr,'original')
    unew=limits(hist[2],tr,rule)
    train=normalize(split(hist,tr,unew))
    small=short(train);start=pilot(small)
    p,info=solve(train,.1,start,curvature(start,small))
    model=dict(lead=h,rule=rule,penalty=.1,**info,**{f'p{j}':v for j,v in enumerate(p)})
    po=parameters(out,h,'original')['M2',0]
    pn=parameters(out,h,rule)['M2',0]
    panel=read(root,h,test=True)
    kept=covered_panel(root,h,mask,rule,test=True)
    use=np.ones(len(panel[0]),bool)
    old=split(panel,use,uold);new=split(panel,use,unew)
    x,y,_,country,_,idx,site=old
    check(np.array_equal(idx,new[5]) and np.array_equal(site,new[6]),"Case mismatch")
    valid=np.isfinite(kept[2][idx,site])
    check(valid.sum()=={24:82372,48:82367}[h],"Unexpected number of direct matches")
    with np.load(root/'evidence/belgium_steps24_48.npz',allow_pickle=False) as f:
        affect=np.flatnonzero(panel[3]==1)[f['station_id']!=6590]
    check(len(affect)==28,"Unexpected matched station count")
    affected=np.isin(site,affect)
    check(np.all(valid[~affected]),"Non-RMI sites changed")
    boot=Boot(old,panel[0])
    forecasts=[('original',po,old),('fixed',p,new),('retuned',pn,new)]
    cuts=[('original',old[2]),('new',new[2])]
    reference={k:raw(x,y,u)[0,:,0] for k,u in cuts}
    values={}
    for name,params,data in forecasts:
        k,t,d,_,_=predict(params,normalize(data))
        scale=np.maximum(data[2],1.)
        for key,threshold in cuts:
            # Change only the verification threshold, after parameterizing forecasts in mm.
            shift=d*scale+threshold
            z=np.maximum(y-threshold,0.)/shift
            tail=crps(k,t*scale/shift,1.,z,np.flatnonzero(z))*shift
            values[name,key]=tail-reference[key]
    rows=[]
    for scope,sites in [('all',np.ones(len(site),bool)),('matched28',affected),('other88',~affected)]:
        common=sites&valid
        def paired_mean(v,keep):
            den=boot.sample(keep.astype(float))
            check(np.min(den)>0,"An empty group occurred in the bootstrap")
            return np.r_[v[keep].mean(),boot.sample(v*keep)/den]
        full=paired_mean(values['original','original'],sites)
        pairs={(f,t):paired_mean(v,common) for (f,t),v in values.items()}
        a=pairs['original','original'];b=pairs['original','new']
        c=pairs['fixed','new'];d=pairs['retuned','new'];e=pairs['retuned','original']
        effects=dict(selection=a-full,threshold_old_forecast=b-a,
                     refit_and_scales_fixed_penalty=c-b,penalty=d-c,
                     forecast_at_new_target=d-b,forecast_at_old_target=e-a,
                     threshold_new_forecast=d-e,net_common=d-a,net_including_selection=d-full)
        np.testing.assert_allclose((a-full)+(b-a)+(c-b)+(d-c),d-full,atol=1e-12)
        def record(kind,name,v):
            low,high=np.quantile(v[1:],[.025,.975])
            rows.append(dict(lead=h,rule=rule,scope=scope,original_n=int(sites.sum()),
                             common_n=int(common.sum()),sites=len(np.unique(site[common])),
                             quantity=kind,term=name,mean_mm=v[0],ci025=low,ci975=high))
        record('comparison','original_before_selection',full)
        for (name,target),v in pairs.items():
            record('comparison',name+'_forecast__'+target+'_target',v)
        for name,v in effects.items():
            record('change',name,v)
    return model,rows


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path);ap.add_argument('mask',type=Path);ap.add_argument('output',type=Path)
    args=ap.parse_args()
    with ProcessPoolExecutor(2) as pool:
        results=list(pool.map(run,[(args.root,args.mask,args.output,h,r)
                                   for r in ('report','explicit6') for h in (24,48)]))
    write(args.output/'direct_fixed_fits.csv',[r[0] for r in results])
    write(args.output/'direct_crossed_targets.csv',[row for _,rows in results for row in rows])
