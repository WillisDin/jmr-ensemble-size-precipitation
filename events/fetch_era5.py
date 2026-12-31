"""Download public ERA5 via ARCO Zarr and retain the regional 0.25 degree subset.
Usage: python fetch_era5.py NEW_DIRECTORY
Requires numpy, numcodecs, curl. No CDS key is needed.
"""
import json, subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from numcodecs import get_codec
URL='https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3/'
out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True)
variables={'msl':'mean_sea_level_pressure','u10':'10m_u_component_of_wind','v10':'10m_v_component_of_wind','t2m':'2m_temperature','tcwv':'total_column_water_vapour'}
def get(key):
    return subprocess.run(['curl','-fsSL','--retry','2','--max-time','70',URL+key],check=True,capture_output=True).stdout
def read_meta(key):return json.loads(get(key))
def read_chunk(name,idx):
    spec=meta[name]['array']
    return np.frombuffer(get_codec(spec['compressor']).decode(get(name+'/'+idx)),dtype=spec['dtype']).reshape(spec['chunks'])
def read_field(arg):
    name,i=arg
    return read_chunk(name,f'{i}.0.0')[0][np.ix_(yy,xx)]
def read_var(n):return (n,{'array':read_meta(n+'/.zarray'),'attrs':read_meta(n+'/.zattrs')})
with ThreadPoolExecutor(max_workers=3) as pool:
    meta=dict(pool.map(read_var,['time','latitude','longitude']+list(variables.values())))
    assert meta['time']['attrs']['units']=='hours since 1900-01-01 00:00:00'
    lat=read_chunk('latitude','0')
    lon=(read_chunk('longitude','0')+180)%360-180
    yy=np.where((lat>=44)&(lat<=61))[0]
    xx=np.where((lon>=-8)&(lon<=20))[0]
    xx=xx[np.argsort(lon[xx])]
    assert len(xx)==113 and len(yy)==69
    for name in variables.values():
        assert meta[name]['attrs']['_ARRAY_DIMENSIONS']==['time','latitude','longitude']
        assert meta[name]['array']['chunks']==[1,721,1440]
    meta['source']=URL
    (out/'era5_source.json').write_text(json.dumps(meta,indent=2))
    for ref in ['2017-01-13','2018-08-10']:
        save=out/f'era5_{ref}.npz'
        if save.exists():continue
        ts=np.datetime64(ref,'h')+np.array([-12,-9,-6,-3,0,3,6])
        ids=(ts-np.datetime64('1900-01-01','h')).astype(int)
        b=meta['time']['array']['chunks'][0]
        for idx in np.unique(ids//b):
            vals=ids[ids//b==idx];np.testing.assert_array_equal(read_chunk('time',str(idx))[vals%b],vals)
        fields={}
        for key,name in variables.items():
            a=np.stack(list(pool.map(read_field,[(name,i) for i in ids])))
            assert np.all(np.isfinite(a))
            print(ref,key,a.min(),a.max(),flush=True)
            fields[key]=a
        np.savez_compressed(save,time=ts,latitude=lat[yy],longitude=lon[xx],**fields)
