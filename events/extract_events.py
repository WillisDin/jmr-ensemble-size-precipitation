"""Build compact data to replay the two event diagnostics.
python extract_events.py INPUTS_LOCAL STATION_CACHE EXTRA_CACHE DATA_DIR
Uses zarr v2 format and the full-precision project precipitation match.
"""
import sys
from pathlib import Path
import numpy as np,pandas as pd,zarr
src,station,extra,out=map(Path,sys.argv[1:])
out.mkdir(parents=True,exist_ok=True)
countries=('austria','belgium','france','germany','netherlands')
dates=np.asarray(['2017-01-13','2018-08-10'],dtype='datetime64[h]')
leads=np.array([24,48])
offsets=np.arange(-18,19,6)
steps=np.arange(6,121,6)
initial=np.arange(np.datetime64('2017-01-01'),np.datetime64('2019-01-01')).astype('datetime64[h]')
it=np.searchsorted(initial,dates[:,None]-leads[None,:].astype('timedelta64[h]'))
assert np.array_equal(initial[it]+leads.astype('timedelta64[h]'),dates[:,None]+np.zeros((1,2),dtype='timedelta64[h]'))
ii=it[:,:,None];jj=(leads[None,:,None]+offsets[None,None,:])//6-1
def get(d,n):
    a=zarr.open_array(str(d/n),mode='r')
    assert a.nchunks_initialized==a.nchunks,(n,d,a.nchunks_initialized,a.nchunks)
    return a[:]
def same(a,b): np.testing.assert_array_equal(a,b)
def align(d,c,post,ens):
    same(get(d,'station_id'),c['station_id'])
    same(get(d,'step'),steps if post else np.arange(0,121,6))
    if (d/'time').exists():
        ta=zarr.open_array(str(d/'time'),mode='r')
        val=get(d,'time');u,ref=ta.attrs['units'].split(' since ')
        dt=np.datetime64(ref)+val.astype(f"timedelta64[{dict(hours='h',seconds='s',days='D')[u]}]")
        same(dt,initial)
    if ens and (d/'number').exists():same(get(d,'number'),np.arange(51))
    if post and ens and (d/'valid_time').exists():
        v=zarr.open_array(str(d/'valid_time'),mode='r')
        assert v.attrs['units'].startswith('hours since ')
        valid=np.datetime64(v.attrs['units'].split(' since ')[1])+get(d,'valid_time').astype('timedelta64[h]')
        same(valid,initial[:,None]+steps[None,:].astype('timedelta64[h]'))
meta=[];obs=[];ens=[];temp=[];tcwv=[];sx=0
for country in countries:
    c=np.load(src/'evidence'/f'{country}_steps24_48.npz')
    same(c['forecast_time_ns'].astype('datetime64[ns]'),initial)
    def dirs(path,suffix):
        return [path/f'stations_{k}_surface{suffix}_{country}.zarr' for k in ['ensemble_forecasts','forecasts_observations']]
    f,o=dirs(station,'_postprocessed')
    align(f,c,True,True);align(o,c,True,False)
    y=get(o,'tp6')[ii,jj,:]
    x=get(f,'tp6').transpose(2,3,0,1,4)[ii,jj,:,:,0]
    for il,h in enumerate(leads):
        same(y[:,il,3],c['forecast_obs_tp_m'][it[:,il],il,:])
        same(x[:,il,3],c['forecast_tp_m'][:,:,:,il].transpose(2,0,1)[it[:,il]])
    same(y[:,0],y[:,1])
    obs.append(y);ens.append(x)
    n=len(c['station_id'])
    m=pd.DataFrame(dict(station=np.arange(sx,sx+n),country=country,station_id=c['station_id'],name=c['station_name'],
                        latitude=c['station_latitude'],longitude=c['station_longitude'],altitude_m=c['station_altitude'],
                        grid_lat=np.nan,grid_lon=np.nan))
    sx+=n
    if country in ('belgium','netherlands') and str(extra)!='-':
        f,o=dirs(extra,'');align(f,c,False,True);align(o,c,False,False)
        m['grid_lat']=get(f,'model_latitude');m['grid_lon']=get(f,'model_longitude')
        a=get(o,'t2m')[ii,jj+1,:];b=get(f,'tcwv').transpose(2,3,0,1,4)[ii,jj+1,:,:,0]
        same(a[:,0],a[:,1])
        temp.append(a);tcwv.append(b)
        print(country,'t2m',np.nanmin(a),np.nanmax(a),'tcwv',np.nanmin(b),np.nanmax(b))
    else:
        temp.append(np.full_like(y,np.nan,dtype='f4'));tcwv.append(np.full_like(x,np.nan,dtype='f4'))
    meta.append(m)
    print(country,y.shape,x.shape,flush=True)
df=pd.concat(meta,ignore_index=True)
scores=[]
for h in leads:
    d=pd.read_parquet(src/'results'/f'step{h}_augmented_scores.parquet')
    d=d.loc[d.date.isin(pd.to_datetime(dates))].copy()
    d['lead']=h
    d['date']=pd.to_datetime(d.date).dt.strftime('%Y-%m-%d')
    scores.append(d)
s=pd.concat(scores,ignore_index=True)
s.to_csv(out/'case_scores.csv',index=False)
df.to_csv(out/'case_stations.csv',index=False)
np.savez_compressed(out/'case_fields.npz',dates=dates,leads=leads,offsets=offsets,init=initial[it],
    obs_m=np.concatenate(obs,axis=3),ens_m=np.concatenate(ens,axis=3),
    t2m=np.concatenate(temp,axis=3),tcwv=np.concatenate(tcwv,axis=3))
# One initialization per day, four successive synoptic hours checked against RMI.
b=station/'stations_forecasts_observations_surface_postprocessed_belgium.zarr'
np.savez_compressed(out/'belgium_audit.npz',date=initial,station_id=get(b,'station_id'),tp_m=get(b,'tp6')[:,:4,:])
