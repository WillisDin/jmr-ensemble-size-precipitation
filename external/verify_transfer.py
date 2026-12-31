"""Validate every table and the two WeatherBench manifests. Offline only."""
from pathlib import Path
import numpy as np
import pandas as pd

def check():
    ref=Path('reference')
    tabs=['sites.csv','timing.csv','hourly_audit.csv','knmi_replacement.csv.gz',
          'subsets_1based.csv','bridge.csv','qc.csv','scores.csv','draw_stats.csv']
    for name in tabs:
        opts={'header':None} if name=='subsets_1based.csv' else {}
        if name=='knmi_replacement.csv.gz' and not (ref/name).is_file():
            df=pd.read_csv(name)
            assert len(df)==187391 and not df.duplicated(['station_id','valid_date']).any()
            assert df.amount_mm.notna().all() and (df.amount_mm>=0).all()
            sums=df.assign(year=df.valid_date.str[:4].astype(int)).groupby(['station_id','year']).amount_mm.agg(['size','sum']).reset_index()
            pd.testing.assert_frame_equal(sums,pd.read_csv(ref/'knmi_annual.csv'),rtol=1e-10,atol=1e-8)
            print('KNMI replacement series: unique keys, annual counts and sums verified. No row-level reference in this edition.')
            continue
        old=pd.read_csv(ref/name,**opts)
        new=pd.read_csv(name,**opts)
        pd.testing.assert_frame_equal(new,old,check_exact=False,rtol=1e-8,atol=1e-10)
        x=old.select_dtypes('number').to_numpy(float)
        y=new.select_dtypes('number').to_numpy(float)
        err=np.nanmax(abs(x-y))
        print(f'PASS {name:26s} {len(new):7d} rows, max absolute difference {err:.3g}')
    draws=pd.read_csv('subsets_1based.csv',header=None).to_numpy()
    assert draws.shape==(100,11) and np.all((draws>0)&(draws<=50))
    assert np.all(np.diff(np.sort(draws,axis=1),axis=1)>0)
    bridge=[]
    for f in sorted(Path('fields').glob('2018-*.npz')):
        with np.load(f) as data:
            assert data['v'].shape==(50,14,18) and np.isfinite(data['v']).all()
            np.testing.assert_array_equal(data['member'],np.arange(1,51))
            bridge.append({k:data[k].item() for k in ('day','h','url','size','gen','bytes','access')})
    assert len(bridge)==96
    pd.testing.assert_frame_equal(pd.read_csv('bridge_sources.csv',dtype={'gen':str}).drop(columns='access'),pd.DataFrame(bridge).drop(columns='access'))
    for name,expected in [('sources.csv',1460),('bridge_sources.csv',96)]:
        tab=pd.read_csv(name,dtype={'gen':str})
        assert len(tab)==expected and tab.url.nunique()==expected
        assert (tab['bytes']>0).all() and (tab['size']>=tab['bytes']).all()
        assert tab['gen'].str.isnumeric().all()
        days=pd.to_datetime(tab.day)
        run=(days-pd.Timestamp('2018-01-01')).dt.days*2
        expected_url='https://storage.googleapis.com/weatherbench2/datasets/ifs_ens/2018-2022-1440x721.zarr/total_precipitation/'+run.astype(str)+'.0.'+(tab.h//6).astype(str)+'.0.0'
        assert (tab.url==expected_url).all()
        print(f'PASS {name:26s} {len(tab):7d} WeatherBench 2 objects')
if __name__=='__main__':
    check()
