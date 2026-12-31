"""Prepare compact Dutch two-window data. Usage: python extract_dutch.py INPUTS_LOCAL STATION_CACHE DATA_DIR"""
from pathlib import Path
import sys
import numpy as np,pandas as pd,zarr
src,cache,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
base=np.load(src/'evidence'/'netherlands_steps24_48.npz')
def value(kind,name):
    a=zarr.open_array(str(cache/f'stations_{kind}_surface_postprocessed_netherlands.zarr'/name),'r')
    assert a.nchunks_initialized==a.nchunks
    return a[:]
ens='ensemble_forecasts';obs='forecasts_observations'
for k in (ens,obs):
    np.testing.assert_array_equal(value(k,'station_id'),base['station_id'])
    np.testing.assert_array_equal(value(k,'step'),np.arange(6,121,6))
X=value(ens,'tp6').transpose(2,3,0,1,4)[:,:,:,:,0].astype(float)*1000
Y=value(obs,'tp6').astype(float)*1000
assert np.min(X)>-.1
X=np.maximum(X,0)
dates=base['forecast_time_ns'].astype('datetime64[ns]').astype('datetime64[D]')
np.testing.assert_array_equal(dates,np.arange(np.datetime64('2017-01-01'),np.datetime64('2019-01-01')))
np.testing.assert_array_equal(Y[:-1,6:8],Y[1:,2:4])
rows=[]
for a,h in enumerate([24,48]):
    k=h//6-1
    np.testing.assert_allclose(X[:,k],np.maximum(base['forecast_tp_m'][:,:,:,a].transpose(2,0,1)*1000,0),atol=1e-6,rtol=0)
    np.testing.assert_array_equal(Y[:,k],base['forecast_obs_tp_m'][:,a,:]*1000)
    d=pd.read_parquet(src/'results'/f'step{h}_augmented_scores.parquet')
    d=d[d.country=='netherlands'].copy()
    day=(d.date.to_numpy().astype('datetime64[D]')-dates[0]).astype(int)-h//24
    # The Dutch stations occupy the last thirty positions in the project.
    site=d.station.to_numpy()-92
    assert site.min()>=0 and site.max()<30
    np.testing.assert_allclose(d.obs_mm,np.maximum(0,Y[day,k,site]),atol=1e-7)
    np.testing.assert_allclose(d.raw_probability,(X[day,k,site]>d.q95_mm.to_numpy()[:,None]).mean(1),atol=1e-10)
    d['station_id']=base['station_id'][site];d['init']=dates[day];d['lead']=h
    d['obs_prev_raw_mm']=Y[day,k-1,site];d['obs_target_raw_mm']=Y[day,k,site]
    d['forecast_prev_mm']=X[day,k-1,site].mean(1);d['forecast_target_mm']=X[day,k,site].mean(1)
    rows.append(d[['date','lead','init','station_id','obs_prev_raw_mm','obs_target_raw_mm','forecast_prev_mm','forecast_target_mm',
        'q95_mm','event_q95','raw_probability','m2_probability','m2_twcrps_mm','raw_twcrps_fair_mm','raw_twcrps_empirical_mm']])
pd.concat(rows,ignore_index=True).to_parquet(out/'dutch_two_windows.parquet',index=False,compression='zstd')
