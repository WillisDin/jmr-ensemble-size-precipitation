#!/usr/bin/env python3
"""Cross-score the two historical threshold definitions without changing case membership."""
from csg import (np, Path, check, argparse, csv, historical, read, limits, split, normalize,
                 short, pilot, curvature, solve, predict, crps)
from fit import write
from score import Boot, raw, parameters
from concurrent.futures import ProcessPoolExecutor


def run(job):
    root,mask,out,h=job
    historical_data=historical(root,h,mask)
    original_data=historical(root,h)
    tr=np.ones(len(historical_data[0]),bool)
    uold=limits(original_data[2],tr,'original')
    unew=limits(historical_data[2],tr,'rmi')
    train=normalize(split(historical_data,tr,unew))
    small=short(train);start=pilot(small)
    p,info=solve(train,.1,start,curvature(start,small))
    model=dict(lead=h,rule='rmi',penalty=.1,**info,**{f'p{j}':v for j,v in enumerate(p)})
    po=parameters(out,h,'original')['M2',0]
    pn=parameters(out,h,'rmi')['M2',0]
    panel=read(root,h,test=True)
    use=np.ones(len(panel[0]),bool)
    old=split(panel,use,uold);new=split(panel,use,unew)
    x,y,_,country,_,idx,site=old
    check(np.array_equal(idx,new[5]) and np.array_equal(site,new[6]),"Case mismatch")
    with mask.open(encoding='utf-8-sig',newline='') as f:
        covered={int(r['station_id']) for r in csv.DictReader(f) if r['mask_end_exclusive']}
    with np.load(root/'evidence/belgium_steps24_48.npz',allow_pickle=False) as f:
        is_changed=np.isin(f['station_id'],list(covered))
        affect=np.flatnonzero(panel[3]==1)[is_changed]
    check(len(affect)==12,'Expected 12 flagged sites')
    affected=np.isin(site,affect)
    boot=Boot(old,panel[0])
    forecasts=[('original',po,old),('rmi_fixed',p,new),('rmi_retuned',pn,new)]
    cuts=[('original',old[2]),('rmi',new[2])]
    reference={k:raw(x,y,u)[0,:,0] for k,u in cuts}
    values={}
    for name,params,data in forecasts:
        features=normalize(data)
        k,t,d,_,_=predict(params,features)
        scale=np.maximum(data[2],1.)
        for key,threshold in cuts:
            # Predictive distribution is fixed in mm before changing the scoring threshold.
            shift=d*scale+threshold
            z=np.maximum(y-threshold,0.)/shift
            tail=crps(k,t*scale/shift,1.,z,np.flatnonzero(z))*shift
            values[name,key]=tail-reference[key]
    a=values['original','original'];b=values['original','rmi']
    c=values['rmi_fixed','rmi'];d=values['rmi_retuned','rmi']
    e=values['rmi_retuned','original']
    effects=dict(target_only_old_forecast=b-a,refit_and_scales_fixed_penalty_at_new_target=c-b,
                 retune_at_new_target=d-c,forecast_at_new_target=d-b,forecast_at_old_target=e-a,
                 target_only_new_forecast=d-e,net=d-a)
    np.testing.assert_allclose((b-a)+(c-b)+(d-c),d-a,atol=1e-12)
    rows=[]
    for scope,keep in [('all',np.ones(len(site),bool)),('affected12',affected),('other104',~affected)]:
        for label,series in [('comparison',values),('change',effects)]:
            for key,v in series.items():
                low,high=boot.interval(v,keep)
                name=key if label=='change' else key[0]+'_forecast__'+key[1]+'_target'
                rows.append(dict(lead=h,scope=scope,n=int(keep.sum()),sites=len(np.unique(site[keep])),
                                 quantity=label,term=name,mean_mm=v[keep].mean(),ci025=low,ci975=high))
    return model,rows


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path);ap.add_argument('mask',type=Path);ap.add_argument('output',type=Path)
    args=ap.parse_args()
    with ProcessPoolExecutor(2) as pool:
        results=list(pool.map(run,[(args.root,args.mask,args.output,h) for h in (24,48)]))
    write(args.output/'rmi_fixed_fits.csv',[r[0] for r in results])
    write(args.output/'crossed_targets.csv',[row for _,rows in results for row in rows])
