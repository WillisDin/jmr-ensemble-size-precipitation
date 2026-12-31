"""Compare original project arrays to the EUPPBench v1 station Zarr archive.
Usage: python crosscheck.py PROJECT_ROOT PATH_WITH_STATION_ZARR_DIRECTORIES
Only the two six-hour windows used in the preprint are compared.
"""
import sys
from pathlib import Path
import numpy as np
import zarr
countries=['austria','belgium','france','germany','netherlands']
src=Path(sys.argv[1])/'evidence'
root=Path(sys.argv[2])
def read(d,name):
    return zarr.open(str(d/name),mode='r')
print('country,field,compared_values,unequal,equal_missing')
for c in countries:
    z = np.load(src/f'{c}_steps24_48.npz',allow_pickle=False)
    for dataset,field in [('reforecasts_observations','reforecast_obs_tp_m'),('forecasts_observations','forecast_obs_tp_m'),('ensemble_forecasts','forecast_tp_m')]:
        d=root/f'stations_{dataset}_surface_postprocessed_{c}.zarr'
        np.testing.assert_array_equal(read(d,'station_id')[:],z['station_id'])
        step=read(d,'step')[:]
        idx=np.flatnonzero(np.isin(step,[24,48]))
        np.testing.assert_array_equal(step[idx],z['step_hours'])
        source=read(d,'tp6')
        v=np.take(source[:],idx,axis=source.attrs['_ARRAY_DIMENSIONS'].index('step'))
        if dataset=='ensemble_forecasts':v=v[...,0]
        a=z[field];assert a.shape==v.shape
        miss=np.isnan(a)&np.isnan(v)
        bad=((a!=v)&~miss).sum()
        print(c,field,a.size,bad,miss.sum(),sep=',',flush=True)
        assert bad==0
# Check the selected valid timestamps against the public coordinate stored with
# the Austrian reforecasts, which is the shared time axis used by the authors.
d=root/'stations_ensemble_reforecasts_surface_postprocessed_austria.zarr'
v=read(d,'valid_time')
with np.load(src/'official_reforecast_coordinates.npz',allow_pickle=False) as z:
    assert v.attrs['units']=='hours since 1997-01-02T06:00:00'
    time=np.datetime64('1997-01-02T06:00:00')+v[:][:,:,z['selected_step_indices']].astype('timedelta64[h]')
    np.testing.assert_array_equal(time.astype('datetime64[ns]'),z['valid_time'])
    np.testing.assert_array_equal(read(d,'year')[:],z['year'])
    np.testing.assert_array_equal(read(d,'step')[:],z['step'])
