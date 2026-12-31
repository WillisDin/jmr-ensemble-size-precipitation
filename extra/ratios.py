"""Mean regression score change divided by the expected empirical raw score change.
Run: python -B extra/ratios.py . new_ratios.csv in a restored archive.
"""
from pathlib import Path
import sys,os,json
for key in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np,pandas as pd

def calc(root,h,archive,fit):
    sys.path[:0]=[str(root/'rank'),str(root/'package'),str(root/'models')]
    import rank_weather,csg
    from m2_replay import evaluate,load_cases
    times,draws,day,x,y,u,par,b=rank_weather.load(root,archive,h,fit,csg)
    eu=archive=='EUPP1718'
    if eu:
        # Follow the archived size curve's exact double-precision increments.
        x,y,u,doy,cc,day=load_cases(root/'package/inputs_local',h,with_index=True)
        b=par[cc]+par[5]*np.sin(2*np.pi*doy/365.25)+par[6]*np.cos(2*np.pi*doy/365.25)
        rng=np.random.default_rng(7291+h)
        orders=np.stack([np.r_[rng.permutation(a),rng.permutation(np.setdiff1d(np.arange(51),a))] for a in draws])
        path=root/'mechanism/size.csv'
        frame=pd.read_csv(path).query('lead==@h')
    else:
        orders=draws
        frame=pd.read_csv(root/'external/reference/scores.csv').query('lead==@h and archive==@archive and fit==@fit and mode=="plan"').set_index('metric')
    w=rank_weather.weather_weights(times)
    sizes=[5,11,21,31,41] if eu else [11]
    n=x.shape[1]
    r=np.maximum(u,1.)
    full=evaluate(x,y,u,r,b,par,True)
    z=np.sort(np.maximum(x-u[:,None],0),axis=1)
    # Identity by adjacent gaps. Mean dispersion per ordered pair, divided by 2.
    j=np.arange(1,n)
    disp=np.diff(z,axis=1)@(j*(n-j))/(n*(n-1))
    raw0=np.abs(z-np.maximum(y-u,0)[:,None]).mean(1)-disp
    out=[]
    for m in sizes:
        a=np.zeros_like(y)
        values=[]
        for ids in orders[:,:m]:
            q=evaluate(x[:,ids],y,u,r,b,par,True)
            a+=q
            values.append((q-full).mean())
        delta=a/len(orders)-full
        f=1/m-1/n
        denom=disp*f
        beta=delta.mean()/denom.mean()
        # No mean of individual ratios. Each resample uses the same fixed sites and days.
        sd=w@np.bincount(day,weights=denom)
        assert np.all(sd>0)
        simulated=(w@np.bincount(day,weights=delta))/sd
        lo,hi=np.quantile(simulated,[.025,.975])
        if eu:
            sub=frame[frame.n==m].set_index('metric')
            model,emp,adj,flips,dfull,dsub,srev=(sub.loc['csg','change'],sub.loc['emp','full'],sub.loc['adj','full'],sub.loc['d_emp','flips'],sub.loc['d_adj','full'],sub.loc['d_adj','mean'],sub.loc['d_adj','flips'])
        else:
            model,emp,adj,flips,dfull,dsub,srev=(frame.loc['CSG','change'],frame.loc['RAWemp','full'],frame.loc['RAWadj','full'],frame.loc['Demp','reverse'],frame.loc['Dadj','full'],frame.loc['Dadj','reduced'],frame.loc['Dadj','reverse'])
        assert abs(delta.mean()-model)<1e-9 and abs(denom.mean()-(emp-adj)*n*f)<1e-9
        assert abs(raw0.mean()-adj)<1e-9 and flips==0
        out.append(dict(archive=archive,lead=h,fit=fit,N=n,m=m,csg_change=delta.mean(),expected_emp_change=denom.mean(),csg_slope=delta.mean()/f,raw_slope=disp.mean(),ratio=beta,lo=lo,hi=hi,mcse=np.std(values,ddof=1)/(10*denom.mean()),emp_reversals=int(flips),adj_full=dfull,adj_mean=dsub,adj_centered=dfull+model,adj_reversals=int(srev)))
        print(archive,h,fit,m,beta,lo,hi,flush=True)
    return out

if __name__=='__main__':
    assert not Path(sys.argv[2]).exists()
    rows=[]
    for h in (24,48):
        for a,f in [('EUPP1718','frozen'),('WB2021','frozen'),('WB2021','report')]:
            rows+=calc(Path(sys.argv[1]).resolve(),h,a,f)
    pd.DataFrame(rows).to_csv(sys.argv[2],index=False,float_format='%.12g',mode='x')
