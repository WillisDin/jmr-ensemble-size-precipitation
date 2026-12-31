"""Deduplicate all available EUPPBench Belgian reforecast six-hour observation windows; preserve zeros.
python extract.py PATH_TO_STATION_DIR PROJECT_ROOT NEW_DESTINATION.csv.gz
"""
from pathlib import Path
import sys,numpy as np,pandas as pd,zarr
root=Path(sys.argv[1]); src=Path(sys.argv[2])/'evidence';target=Path(sys.argv[3])
assert not target.exists()
d=root/'stations_reforecasts_observations_surface_postprocessed_belgium.zarr'
def read(path):return zarr.open_array(str(path),mode='r')
vt=read(root/'stations_ensemble_reforecasts_surface_postprocessed_austria.zarr'/'valid_time')
assert vt.attrs['units']=='hours since 1997-01-02T06:00:00'
t=np.datetime64('1997-01-02T06','h')+vt[:].astype('timedelta64[h]')
o=read(d/'tp6')[:]
ids=read(d/'station_id')[:];steps=read(d/'step')[:]
z=np.load(src/'belgium_steps24_48.npz');a=np.load(src/'official_reforecast_coordinates.npz')
np.testing.assert_array_equal(steps,a['step'])
np.testing.assert_array_equal(ids,z['station_id'])
ix=a['selected_step_indices']
np.testing.assert_array_equal(t[:,:,ix],a['valid_time'])
np.testing.assert_array_equal(o[:,:,ix,:],z['reforecast_obs_tp_m'])
sel=(t>=np.datetime64('1997-01-01'))&(t<np.datetime64('2017-01-01'))
u,i,j=np.unique(t[sel],return_index=True,return_inverse=True)
v=o[sel][i]
np.testing.assert_array_equal(o[sel],v[j])
assert np.isfinite(v).all()
out=pd.DataFrame(v*1000,columns=ids,index=pd.DatetimeIndex(u,name='timestamp'))
assert len(out)==29215 and np.diff(out.index.values).min()==np.timedelta64(6,'h')
out.to_csv(target,float_format='%.16g',compression='gzip')
print('Matched',sel.sum(),'windows;',len(out),'unique valid times. No disagreements.')
df=root/'stations_forecasts_observations_surface_postprocessed_belgium.zarr'
tv=z['forecast_time_ns'].astype('datetime64[ns]')[:,None]+steps[None,:].astype('timedelta64[h]')
fo=read(df/'tp6')[:]
np.testing.assert_array_equal(read(df/'station_id')[:],ids)
np.testing.assert_array_equal(read(df/'step')[:],steps)
np.testing.assert_array_equal(fo[:,ix,:],z['forecast_obs_tp_m'])
uf,ii,jj=np.unique(tv.ravel(),return_index=True,return_inverse=True)
flat=fo.reshape(-1,len(ids));vv=flat[ii]
np.testing.assert_array_equal(flat,vv[jj])
ftarget=target.with_name('eupp_forecast_6h.csv.gz')
assert not ftarget.exists()
pd.DataFrame(vv*1000,columns=ids,index=pd.DatetimeIndex(uf,name='timestamp')).to_csv(ftarget,float_format='%.16g',compression='gzip')
print('Matched',tv.size,'forecast windows;',len(uf),'unique valid times. No disagreements.')
