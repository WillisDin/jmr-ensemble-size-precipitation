"""Re-estimate CSG for true 12-hour totals and check date sensitivity.
Run from an archive using python -B duration/run.py . STATION_STORE_DIR NEW_OUTPUT_DIR.
"""
from pathlib import Path
import os,sys,json,csv
from concurrent.futures import ProcessPoolExecutor
for label in ['VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[label]='1'
sys.dont_write_bytecode=True
root,store,dest=map(lambda a: Path(a).resolve(),sys.argv[1:4])
sys.path[:0]=[str(root/'models'),str(root/'data_access'),str(Path(__file__).resolve().parent)]
import csg,prepare as src
import numpy as np
from functools import lru_cache

@lru_cache(maxsize=2)
def archive(historical,h):
    x=[]; y=[]; groups=[]
    key='reforecast' if historical else 'forecast'
    ns=[]
    for j,c in enumerate(csg.COUNTRIES):
        n=src.SITES[c]
        a,b=[store/f'stations_{src.STORES[k]}_surface_postprocessed_{c}.zarr' for k in (key,key+'_obs')]
        ids=src.vector(a,'station_id')
        assert np.array_equal(ids,src.vector(b,'station_id'))
        ns.extend(ids)
        for z in [a,b]:
            step=src.vector(z,'step')
            assert np.array_equal(step,np.arange(6,121,6)) and src.field(z,'step').attrs['units']=='hours'
            if historical: assert np.array_equal(src.vector(z,'year'),np.arange(1,21))
        assert np.array_equal(src.vector(a,'number'),np.arange(11 if historical else 51))
        def calendar(z):
            k=src.field(z,'time')
            return src.time_values(k,src.ordered(k,('time',)))
        assert np.array_equal(calendar(a),calendar(b))
        ix=np.array([h//6-2,h//6-1])
        v=src.field(a,'valid_time')
        dims=('time','year','step') if historical else ('time','step')
        vt=src.time_values(v,src.ordered(v,dims,src.slice_steps(v,ix)))
        assert np.all(vt[...,1]-vt[...,0]==np.timedelta64(6,'h'))
        if j==0: times=vt
        else: assert np.array_equal(vt,times)
        X=src.precipitation(a,key,ix,n).astype(float)*1000
        Y=src.precipitation(b,key+'_obs',ix,n)*1000
        if historical:
            X=X.transpose(1,3,0,2,4)
            Y=Y.transpose(0,1,3,2)
            keep=(vt[...,0]>=np.datetime64('1997-01-01')) & (vt[...,1]<np.datetime64('2017-01-01'))
            order=np.argsort(vt[...,0][keep])
            X=X[keep][order];Y=Y[keep][order];vt=vt[keep][order]
            assert len(vt)==len(np.unique(vt[:,0]))==4074
        else:
            X=X.transpose(2,0,1,3);Y=Y.transpose(0,2,1)
            assert np.array_equal(calendar(a),np.arange(np.datetime64('2017-01-01'), np.datetime64('2019-01-01')))
            assert np.array_equal(vt,calendar(a)[:,None]+np.array([h-6,h],dtype='timedelta64[h]'))
        assert np.all(vt[:,0].astype('datetime64[h]').astype(int)%24==18)
        assert (X>-.1).all()
        x.append(np.maximum(X,0));y.append(np.maximum(Y,0));groups.extend([j]*n)
    return vt,np.concatenate(x,1),np.concatenate(y,1),np.asarray(groups),np.asarray(ns)

def train(job,chosen=None):
    h,fold=job
    times,x,y,groups,_=archive(True,h)
    dates=times[:,1].astype('datetime64[D]')
    years=dates.astype('datetime64[Y]').astype(int)+1970
    panel=dates,x.sum(-1),y.sum(-1),groups
    if fold>=0:
        start=1997+fold*4
        hold=(years>=start)&(years<start+4)
    else: hold=np.zeros(len(dates),bool)
    u=csg.limits(panel[2],~hold,'original')
    tr=csg.normalize(csg.split(panel,~hold,u))
    if fold>=0: va=csg.normalize(csg.split(panel,hold,u))
    sub=csg.short(tr);p=csg.pilot(sub);H=csg.curvature(p,sub)
    results=[];pars=[]
    for lam in ([.1,.01,0.,1.] if fold>=0 else [chosen]):
        init=pars[0] if lam==1. and pars else p
        p,info=csg.solve(tr,lam,init,H)
        assert info["converged"]
        pars.append(p)
        results.append(dict(lead=h,fold=fold+1,penalty=lam,n_valid=len(va[0]) if fold>=0 else 0,
                            valid_scaled_crps=csg.validate(p,va) if fold>=0 else '',**info,
                            **{'p'+str(k):v for k,v in enumerate(p)}))
    print('fit',h,fold+1,[(row['penalty'],row['valid_scaled_crps']) for row in results],flush=True)
    return results

def write(name,rs):
    with (dest/name).open('x',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)

def fit():
    dest.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(4) as pool:
        cv=[r for rs in pool.map(train,[(h,k) for h in [48,24] for k in range(5)]) for r in rs]
    write('validation.csv',cv)
    final=[]
    for h in (48,24):
        means={k:np.mean([row['valid_scaled_crps'] for row in cv if row['penalty']==k and row['lead']==h]) for k in [0.,.01,.1,1.]}
        chosen=max(k for k in means if means[k]<=min(means.values())*1.001)
        print(h,means,'selected',chosen,flush=True)
        final.extend(train((h,-1),chosen))
    write('final.csv',final)
    return final

sys.path.insert(0,str(root/'package'))
from m2_replay import evaluate

def read(path):
    with (root/path).open(encoding='utf8') as f:
        return list(csv.DictReader(f))

def coefficients(row):
    return np.array([float(row['p'+str(k)]) for k in range(13)])

def scores(X,Y,U,dates,p):
    day=dates.astype('datetime64[D]')
    doy=(day-day.astype('datetime64[Y]').astype('datetime64[D]')).astype(int)+1
    phi=doy*2*np.pi/365.25
    b=p[4]+p[5]*np.sin(phi)+p[6]*np.cos(phi)
    L=evaluate(X,Y,U,np.maximum(1,U),b,p,True)
    z=np.sort(np.maximum(X-U[:,None],0),axis=1)
    m=z.shape[1]
    j=np.arange(1,m)
    R=(np.mean(np.abs(z-np.maximum(Y-U,0)[:,None]),axis=1)
       -np.sum(np.diff(z,axis=1)*(j*(m-j)),axis=1)/(m*(m-1)))
    return np.array([L,R,L-R])

def fixed(h):
    return np.array(json.loads((root/f'package/inputs_local/inputs/outputs/models/step{h}_m2_summary.json').read_text())['final_fit']['params'])

event=np.datetime64('2018-08-10')

def transfer():
    """Reproduce the perturbation-only comparison on all dates and delete one valid day."""
    draws=np.loadtxt(root/'external/reference/subsets_1based.csv',delimiter=',',dtype=int)-1
    assert draws.shape==(100,11) and draws.min()==0 and draws.max()==49
    assert (np.diff(np.sort(draws,axis=1),axis=1)>0).all()
    ref=read('external/reference/scores.csv')
    rows=[]
    draw_scores=[]
    for h in (24,48):
        times,fc,obs,c,ids=archive(False,h)
        dates=times[:,1].astype('datetime64[D]')
        x=fc[...,1][:,c==4,1:]
        y=obs[...,1][:,c==4]
        q={int(r['station_id']):float(r['q95_mm'] or 'nan') for r in read('models/thresholds.csv')
           if r['lead']==str(h) and r['rule']=='original' and r['country']=='netherlands'}
        u=np.array([q[i] for i in ids[c==4]])
        d,s=np.where(np.isfinite(u+y)&np.isfinite(x).all(2)&(x.min(2)>-.1))
        X=np.maximum(0,x[d,s]);Y=np.maximum(0,y[d,s])
        def one(A):
            return scores(A,Y,u[s],dates[d],fixed(h))
        full=one(X)
        red=np.stack([one(X[:,idx]) for idx in draws])
        for label,mask in [('all',d>=0),('Aug10',dates[d]==event),('all_no_Aug10',dates[d]!=event)]:
            L,R,D=full[:,mask].mean(1)
            lp,rp,dp=red[:,:,mask].mean(2).T
            row=dict(lead=h,group=label,dates=np.unique(d[mask]).size,n=mask.sum(),
                     L50_mm=L,R50_mm=R,D50_mm=D,L11_mm=lp.mean(),R11_mm=rp.mean(),
                     D11_mm=dp.mean(),delta_L_mm=lp.mean()-L,delta_D_mm=dp.mean()-D,
                     fixed_raw_D11_mm=lp.mean()-R,reversals=(dp*D<0).sum())
            draw_scores.extend(dict(lead=h,group=label,draw=k,L11_mm=lp[k],R11_mm=rp[k],D11_mm=dp[k])
                               for k in range(len(draws)))
            if label=='all':
                refh={r['metric']:r for r in ref if r['lead']==str(h) and r['archive']=='EU1718'
                      and r['mode']=='plan' and r['fit']=='frozen'}
                for name,a,b in [('CSG',L,lp),('RAWadj',R,rp),('Dadj',D,dp)]:
                    np.testing.assert_allclose([a,b.mean()],[float(refh[name][k]) for k in ('full','reduced')],rtol=0,atol=1e-12)
                assert row['reversals']==int(refh['Dadj']['reverse'])
            rows.append(row)
    write('transfer.csv',rows)
    write('draws.csv',draw_scores)


def leave_one_out(daily):
    """Omit each date in turn from each 51-member comparison."""
    rows=[]
    for h in (24,48):
        for group in ('all','selected'):
            a=[r for r in daily if int(r['lead'])==h and (group=='all' or int(r['selected']))]
            counts=np.array([int(r['n']) for r in a])
            for label in (['prev','last','total'] if h==48 else ['last','total']):
                v=counts*np.array([float(r['D_'+label+'_mm']) for r in a])
                omit=(v.sum()-v)/(counts.sum()-counts)
                rows.append(dict(lead=h,group=group,window=label,dates=len(a),
                                 D_mm=v.sum()/counts.sum(),minimum_mm=omit.min(),
                                 omit_min=a[omit.argmin()]['date'],maximum_mm=omit.max(),
                                 omit_max=a[omit.argmax()]['date'],sign_changes=(omit*v.sum()<0).sum()))
    write('leave_one_out.csv',rows)

def compare(final):
    rows=[]
    thresholds=[]
    daily_scores=[]
    for h in (48,24):
        _,_,Y,_,ids=archive(True,h)
        u12=csg.limits(Y.sum(-1),np.ones(len(Y),bool),'original')
        p12=coefficients(next(r for r in final if int(r['lead'])==h))
        q=sorted([r for r in read('models/thresholds.csv') if r['lead']==str(h) and r['rule']=='original'],key=lambda r:int(r['index']))
        assert np.array_equal(ids,[int(r['station_id']) for r in q])
        u6=np.array([float(r['q95_mm'] or 'nan') for r in q])
        assert np.array_equal(np.isfinite(u6),np.isfinite(u12)) and np.isfinite(u12).sum()==116
        for i in np.flatnonzero(np.isfinite(u12)):
            thresholds.append(dict(lead=h,station_id=ids[i],q12_mm=u12[i],n=np.isfinite(Y[:,i].sum(-1)).sum()))
        time,x,y,c,keys=archive(False,h)
        assert np.array_equal(keys,ids)
        d,s=np.where((c==4)[None,:] & np.isfinite(u12)[None,:] & np.isfinite(y).all(-1))
        dates=time[:,1].astype('datetime64[D]')
        count=np.bincount(d)
        assert len(count)==730 and count.min()>0
        x1,x2=x[d,s,:,0],x[d,s,:,1]
        y1,y2=y[d,s,0],y[d,s,1]
        def daily(values):
            return np.bincount(d,weights=values)/count
        sums=dict(obs_prev_mm=y1,obs_last_mm=y2,obs_total_mm=y1+y2,
                  ens_prev_mm=x1.mean(1),ens_last_mm=x2.mean(1),ens_total_mm=(x1+x2).mean(1))
        def add(kind,X,Y,U,dt,p):
            L,R,D=scores(X,Y,U[s],dt[d],p)
            sums.update({f'L_{kind}_mm':L,f'R_{kind}_mm':R,f'D_{kind}_mm':D})
        if h==48:
            u42=csg.limits(Y[...,0],np.ones(len(Y),bool),'original')
            q42={int(r['station_id']):float(r['q42_mm']) for r in read('window/thresholds.csv')}
            np.testing.assert_allclose(u42[np.isfinite(u42)],[q42[i] for i in ids[np.isfinite(u42)]],rtol=0,atol=1e-10)
            add('prev',x1,y1,u42,time[:,0],coefficients(read('window/final.csv')[0]))
        else:
            sums.update({f'{k}_prev_mm':None for k in 'LRD'})
        add('last',x2,y2,u6,time[:,1],fixed(h))
        add('total',x1+x2,y1+y2,u12,time[:,1],p12)
        wet=(daily(sums['obs_total_mm'])>=3)&(daily(sums['ens_total_mm'])>=3)
        eventday=dates==event
        table={k:daily(values) if values is not None else ['']*len(dates) for k,values in sums.items()}
        for j,date in enumerate(dates):
            daily_scores.append(dict(lead=h,date=str(date),n=count[j],selected=int(wet[j]),
                                     **{k:v[j] for k,v in table.items()}))
        if h==48: assert wet.sum()==54 and count[wet].sum()==1484
        for group,mask in [('all',count>0),('all_no_Aug10',~eventday),('Aug10',eventday),
                           ('selected',wet),('selected_no_Aug10',wet & ~eventday),
                           ('Jan13',dates==np.datetime64('2017-01-13'))]:
            row=dict(lead=h,group=group,dates=mask.sum(),n=count[mask].sum())
            row.update({k:values[mask[d]].mean() if values is not None else '' for k,values in sums.items()})
            print(h,group,row['dates'],row['n'],*(row[k] for k in ('D_prev_mm','D_last_mm','D_total_mm','ens_total_mm','obs_total_mm')),flush=True)
            rows.append(row)
    write('windows.csv',rows)
    write('daily.csv',daily_scores)
    leave_one_out(daily_scores)
    write('thresholds.csv',thresholds)

if __name__=='__main__':
    compare(fit())
    transfer()
