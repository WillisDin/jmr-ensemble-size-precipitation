"""Validate source panels and select the nearest archived grid point for each station."""
from pathlib import Path
import sys
import numpy as np,pandas as pd

HOURS=[18,24,42,48]
DATES=pd.date_range('2019-01-01','2022-12-31',freq='4D')
BRIDGE=pd.to_datetime([f'2018-{m:02}-{d:02}' for m in range(1,13) for d in [1,15]])
def sites(root):
    a=pd.read_csv(root/'dwd/results/sites.csv',converters={k:float for k in ['lat','lon','q95_24','q95_48']})
    b=pd.read_csv(root/'knmi/results/sites.csv',converters={k:float for k in ['lat','lon','q24_mm','q48_mm']})
    a['group']=a.group.map({'original':'DE','new':'newDE'});a['country']=3
    b=b.rename(columns={'q24_mm':'q95_24','q48_mm':'q95_48'});b['country']=4;b['group']='NL'
    df=pd.concat([b[a.columns],a],ignore_index=True)
    assert df.group.value_counts().to_dict()=={'NL':28,'DE':47,'newDE':51}
    assert df.notna().all().all()
    for k in ['lat','lon']:
        df['cell_'+k]=np.ceil(4*df[k]-.5)/4
        assert ((df[k]-df['cell_'+k]).abs()<=.125).all()
    assert df.loc[(df.country==4)&(df.station_id==280),'cell_lat'].item()==53.
    return df

def extract(root,fields,dest):
    tab=sites(root);tim=BRIDGE.append(DATES)
    assert len(tim)==390 and tim.is_unique
    cube=np.zeros((len(tim),len(tab),50,4),'f4')
    rows=[]
    for i,t in enumerate(tim):
        for j,h in enumerate(HOURS):
            with np.load(fields/f'{t.date()}_{h}.npz',allow_pickle=False) as z:
                assert str(z['day'])==str(t.date()) and z['h']==h
                assert np.array_equal(z['member'],np.arange(1,51))
                assert np.array_equal(z['lat'],np.arange(548,577)*.25-90) and np.array_equal(z['lon'],np.arange(12,62)*.25)
                assert str(z['url']).endswith('2018-2022-1440x721.zarr/total_precipitation/'+str((t-pd.Timestamp('2018-01-01')).days*2)+f'.0.{h//6}.0.0')
                r=np.argmin(abs(tab.lat.to_numpy()[:,None]-z['lat'][None,:]),axis=1)
                s=np.argmin(abs(tab.lon.to_numpy()[:,None]-z['lon'][None,:]),axis=1)
                assert np.array_equal(tab.cell_lat,z['lat'][r]) and np.array_equal(tab.cell_lon,z['lon'][s])
                cube[i,:,:,j]=z['v'][:,r,s].T
                rows.append({k:z[k].item() for k in ['day','h','gen','size','bytes','url','access']})
    assert np.isfinite(cube).all()
    dest.mkdir(parents=True,exist_ok=False)
    tab.to_csv(dest/'stations.csv',index=False)
    pd.DataFrame(rows).to_csv(dest/'sources.csv',index=False)
    np.savez_compressed(dest/'cumulative.npz',init=tim.to_numpy(dtype='datetime64[D]'),tp_m=cube,station=tab.station_id.to_numpy(),country=tab.country.to_numpy(),hours=HOURS)
    print(len(rows),'sources and',cube.size,'cumulative totals. Bytes read',sum(x['bytes'] for x in rows))
if __name__=='__main__':
    extract(*[Path(p).resolve() for p in sys.argv[1:]])
