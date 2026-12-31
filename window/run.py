"""Score the two adjacent windows in the Dutch case studies.
Run from an archive using python -B window/run.py . STATION_STORE_DIR NEW_OUTPUT_DIR.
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

@lru_cache(maxsize=1)
def archive(historical):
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
        ix=np.array([6,7])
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
            keep=(vt[...,0]>=np.datetime64('1997-01-01')) & (vt[...,0]<np.datetime64('2017-01-01'))
            order=np.argsort(vt[...,0][keep])
            X=X[keep][order];Y=Y[keep][order];vt=vt[keep][order]
            assert len(vt)==len(np.unique(vt[:,0]))==4074
        else:
            X=X.transpose(2,0,1,3);Y=Y.transpose(0,2,1)
            assert np.array_equal(calendar(a),np.arange(np.datetime64('2017-01-01'), np.datetime64('2019-01-01')))
            assert np.array_equal(vt,calendar(a)[:,None]+np.array([42,48],dtype='timedelta64[h]'))
        assert np.all(vt[:,0].astype('datetime64[h]').astype(int)%24==18)
        assert (X>-.1).all()
        x.append(np.maximum(X,0));y.append(Y);groups.extend([j]*n)
    return vt,np.concatenate(x,1),np.concatenate(y,1),np.asarray(groups),np.asarray(ns)

def train(fold,chosen=None):
    times,x,y,groups,_=archive(True)
    dates=times[:,0].astype('datetime64[D]')
    years=dates.astype('datetime64[Y]').astype(int)+1970
    panel=dates,x[...,0],y[...,0],groups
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
        pars.append(p)
        results.append(dict(fold=fold+1,penalty=lam,n_valid=len(va[0]) if fold>=0 else 0,
                            valid_scaled_crps=csg.validate(p,va) if fold>=0 else '',**info,
                            **{'p'+str(k):v for k,v in enumerate(p)}))
    print('fit',fold+1,[(row['penalty'],row['valid_scaled_crps']) for row in results],flush=True)
    return results

def write(name,rs):
    with (dest/name).open('x',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)

def main():
    dest.mkdir(parents=True)
    with ProcessPoolExecutor(4) as pool:
        cv=[row for group in pool.map(train,range(5)) for row in group]
    write('validation.csv',cv)
    means={k:np.mean([row['valid_scaled_crps'] for row in cv if row['penalty']==k]) for k in [0.,.01,.1,1.]}
    chosen=max(k for k in means if means[k]<=min(means.values())*1.001)
    print('means',means,'selected',chosen,flush=True)
    fit=train(-1,chosen)
    assert fit[0]['n_train']==463260
    write('final.csv',fit)
    from adjacent import compare
    compare(root,archive,fit[0],write)

if __name__=='__main__':
    main()
