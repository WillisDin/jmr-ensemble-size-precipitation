"""Spot checks of original input pairs by CDF integration.
Run with the restored author archive as argument 1 and the folder containing
issuance, support and reporting as argument 2. Requires NumPy, pandas and SciPy.
"""
import os,sys,json
for k in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial import KDTree
root=Path(sys.argv[1]);out=Path(sys.argv[2])
e=root/'package/inputs_local/evidence'
def raw(p):return 1000*p.astype(float)
def rain(p):return np.maximum(0.,raw(p))
def cdf(x,y):
    # Each interval contributes the squared difference of the two CDFs.
    # Below the observation H=0, above it H=1. Split intervals at y.
    z=np.sort(x,axis=-1)
    xx=np.concatenate((np.zeros_like(z[:,:1]),z),axis=1)
    widths=np.diff(xx,axis=1)
    below=np.diff(np.minimum(xx,y[:,None]),axis=1)
    above=widths-below
    beyond=np.maximum(0.,y-z[:,-1])
    m=z.shape[1];n=np.arange(m)
    def sum_crps(f):
        return (below*(f*f)+above*(1-f)**2).sum(1)+beyond
    def quant(k):
        # At CDF count i/m, the midpoint representation assigns
        # mass floor(k*i/m+1/2)/k. Integer arithmetic preserves ties.
        return sum_crps(((2*n*k+m)//(2*m))/k)
    f=n/m
    u=(widths*f*(1-f)).sum(1)*m/(m-1)
    return sum_crps(f),u,quant
def features(x,r,day):
    u=np.log1p(x.mean(axis=1)/r)
    w=0.5*np.log1p(np.std(x,axis=1,ddof=1)/r)
    phase=2*np.pi/365.25*day
    return np.array([u,w,0.1*np.sin(phase),0.1*np.cos(phase)]).T
def past(label,step,h):
    with np.load(e/'official_reforecast_coordinates.npz') as t:
        d=t['valid_time'][:,:,step].astype('datetime64[D]')
    ix=np.where((d>=np.datetime64('1997-01-01'))&(d<np.datetime64('2017-01-01')))
    train=pd.DatetimeIndex(d[ix]);assert len(train)==4074
    with np.load(e/(label+'_steps24_48.npz')) as a:
        ob=rain(a['reforecast_obs_tp_m'][ix[0],ix[1],step,:])
        ft=rain(a['reforecast_tp_m'][:,ix[0],:,ix[1],step])
        yo=rain(a['forecast_obs_tp_m'][:,step,:])
        forecast=rain(a['forecast_tp_m'][:,:,:,step].transpose(2,0,1))
        dates=pd.DatetimeIndex(a['forecast_time_ns'].astype('datetime64[ns]'))
    j,s=np.where(np.isfinite(ob))
    th=np.array([np.nanquantile(col,.95,method='median_unbiased') if np.isfinite(col).any() else np.nan for col in ob.T])
    r=np.maximum(1.,th[s])
    arr=ft[j,s]
    assert arr.shape==(len(j),11)
    crd=features(arr,r,train.day_of_year.to_numpy()[j]); priority=np.random.default_rng(20261229+h+countries.index(label)).permutation(len(j))
    return (KDTree(crd,leafsize=16),priority,ob[j,s]/r),th,dates,forecast,yo
def retrieve(pool,features):
    kd,priority,values=pool
    key,reverse=np.unique(features,axis=0,return_inverse=True)
    dist,idx=kd.query(key,k=101,workers=1)
    take=idx[:,:100].copy()
    for i in np.flatnonzero(dist[:,99]==dist[:,100]):
        ids=np.asarray(kd.query_ball_point(key[i],r=dist[i,99]+1.e-12))
        dd=((kd.data[ids]-key[i])**2).sum(axis=1)
        take[i]=ids[np.lexsort((priority[ids],dd))[:100]]
    return values[take[reverse.reshape(-1)]]
def day_score(pool,u,x,y,valid,draws):
    n=x.shape[1]
    y=np.maximum(y-u,0)
    r=np.maximum(u,1.)
    probs=np.full(len(y),valid.day_of_year)
    # Stack the same full and subset input lists for all sites.
    def process(fc,obs,threshold,scale,doy):
        forecast=retrieve(pool,features(fc,scale,doy))*scale[:,None]
        fv,bv,q=cdf(np.maximum(forecast-threshold[:,None],0),obs)
        rawf,rawb,_=cdf(np.maximum(fc-threshold[:,None],0),obs)
        return np.array([fv,bv,q(n),q(11),rawf,rawb]).T
    f=process(x,y,u,r,probs).sum(axis=0)
    xr=x[:,draws].reshape(-1,11)
    g=process(xr,*[v.repeat(len(draws)) for v in (y,u,r,probs)]).sum(axis=0)/len(draws)
    return np.array([len(y),f[1],g[1],f[0],g[0],f[2],g[2],g[3],f[4],g[4],f[5]*(1/11-1/n)])
def mask_score(pool,u,x,y,t,draws):
    ok=np.isfinite(y+u)&np.isfinite(x).all(1)&(x.min(1)>-.1)
    return day_score(pool,u[ok],np.maximum(x[ok],0.),y[ok],t,draws)
countries=['austria','belgium','france','germany','netherlands']
d=pd.read_csv(out/'issuance/daily.csv',parse_dates=['init'])
stats=['n','bf','br','lf','lr','qf','qr','q11','rf','rr','expected']
daily=d.set_index(['init','group','lead'])[stats]
t=pd.read_csv(root/'regional/results/stations.csv',converters={k:float for k in ('q95_24','q95_48')})
with np.load(root/'regional/private/cumulative.npz') as z:
    dates_reg=pd.DatetimeIndex(z['init']);tp=z['tp_m'].astype(float)
    assert list(t.station_id)==list(z['station'])
with np.load(root/'dwd/local/obs.npz') as z:
    de=pd.DataFrame(z['y_mm'],index=pd.DatetimeIndex(z['dates']),columns=z['station_id'])
nl=pd.read_csv(root/'knmi/private/observations.csv.gz',parse_dates=['date'],converters={'y_mm':lambda z:float(z) if z else np.nan}).pivot(index='date',columns='station_id',values='y_mm')
total=0;errors=[]
for step,h in enumerate([24,48]):
    picks=np.array(json.loads((root/f'package/inputs_local/results/step{h}_original_unrestricted_subsets.json').read_text()))
    subs=np.loadtxt(root/'external/reference/subsets_1based.csv',delimiter=',',dtype=int)-1
    assert all(s.shape==(100,11) and all(len(set(row))==11 for row in s) for s in (picks,subs))
    delta=pd.Timedelta(hours=h)
    panel=d[d.lead==h]
    eu=panel[panel.group=='Europe'].sort_values('rf')
    reg=panel[(panel.group!='Europe')&(panel.init.dt.year!=2021)].groupby('init').sum(numeric_only=True).sort_values('rf')
    # Three dates per panel, including a large raw score and a dry/mild case.
    euro=eu.iloc[[55,364,-1]].init;later=reg.iloc[[26,136,-1]].index
    sums={k:np.zeros(len(stats)) for k in euro}
    for c,label in enumerate(countries):
        pool,u,dt,x,y=past(label,step,h)
        for day in euro:
            i=dt.get_loc(day)
            sums[day]+=mask_score(pool,u,x[i],y[i],day+delta,picks)
        for group in {3:['DE','newDE'],4:['NL']}.get(c,[]):
            rows=t[t.group==group]
            yframe=(nl if group=='NL' else de)[rows.station_id]
            for day in later:
                i=dates_reg.get_loc(day)
                f=np.diff(tp[i,rows.index,:,2*step:2*step+2],axis=2).squeeze(-1)*1000
                value=mask_score(pool,rows[f'q95_{h}'].to_numpy(),f,yframe.loc[day+delta].to_numpy(),day+delta,subs)
                saved=daily.loc[day,group,h].to_numpy()
                errors.append(np.max(np.abs(value-saved)));total+=value[0]
                np.testing.assert_allclose(value,saved,atol=3e-10,rtol=0)
    for day,value in sums.items():
        saved=daily.loc[day,'Europe',h].to_numpy()
        errors.append(np.max(np.abs(value-saved)));total+=value[0]
        np.testing.assert_allclose(value,saved,atol=3e-10,rtol=0)
    print(h,'h',len(errors),'group-date sums,',int(total),'cases,',int(total*101),'conditional forecasts, max abs error',max(errors),flush=True)
