"""Extract the northern candidate for Eelde and check every selected 2021 forecast cell.
Usage from the external directory: python slice_north.py [PATH_TO_FIELDS]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

fields=Path(sys.argv[1] if len(sys.argv)>1 else 'fields')
root=Path('stations.npz')
sites=pd.read_csv('sites.csv' if Path('sites.csv').exists() else 'reference/sites.csv')
with np.load(root) as f:
    dt=pd.DatetimeIndex(f['init'])
    st=f['station_id']
    np.testing.assert_array_equal(st,sites.id)
    leads=f['leads']
    expected=f['tp_m']
assert len(dt)==365 and list(leads)==[18,24,42,48]
extra=np.empty((len(dt),50,len(leads)),dtype=np.float32)
rows=[]
for i,d in enumerate(dt):
    for k,h in enumerate(leads):
        with np.load(fields/f'{d.date()}_{h}.npz') as f:
            assert f['h']==h and str(f['day'])==str(d.date())
            np.testing.assert_array_equal(f['member'],np.arange(1,51))
            lat=f['lat'];lon=f['lon'];v=f['v']
            assert v.dtype=='float32'
            sy=np.argmin(abs(lat[:,None]-sites.lat.to_numpy()),axis=0)
            sx=np.argmin(abs(lon[:,None]-sites.lon.to_numpy()),axis=0)
            np.testing.assert_array_equal(lat[sy],sites.cell_lat)
            np.testing.assert_array_equal(lon[sx],sites.cell_lon)
            np.testing.assert_array_equal(v[:,sy,sx].T,expected[i,:,:,k])
            extra[i,:,k]=v[:,np.where(lat==53.25)[0][0],np.where(lon==6.5)[0][0]]
            rows.append({n:f[n].item() for n in ['day','h','url','size','gen','bytes','access']})
pd.testing.assert_frame_equal(pd.read_csv('sources.csv',dtype={'gen':str}),pd.DataFrame(rows))
assert np.isfinite(extra).all()
with open('north_280.npz','xb') as f:
    np.savez_compressed(f,tp_m=extra,init=dt.values,leads=leads,latitude=53.25,longitude=6.5,member=np.arange(1,51))
print('Verified 1,460 source rows and 2,190,000 station values. Wrote 73,000 northern cell values.')
