"""From the two archives to a station-by-initialization table. Run inside external/."""
from pathlib import Path
import numpy as np, pandas as pd,sys
ev=Path('../package/inputs_local/evidence')
d=np.load(ev/'netherlands_steps24_48.npz')
st=d['station_id']; lat=d['station_latitude'];lon=d['station_longitude']
def month(year,m):
    uncompressed=Path(f'knmi/{year}{m:02d}.txt')
    return uncompressed if uncompressed.exists() else Path(str(uncompressed)+'.gz')
def knmi(year):
    hh=pd.concat([pd.read_csv(a,comment='#',header=None,skipinitialspace=True,
        names=['st','dt','hh','prec']) for a in (month(year,m) for m in range(1,13))])
    assert set(hh.st)==set(st) and hh.prec.min()==-1 and hh.hh.between(1,24).all()
    hh['end']=pd.to_datetime(hh.dt.astype(str),format='%Y%m%d')+pd.to_timedelta(hh.hh,unit='h')
    hourly=hh.drop_duplicates().pivot(index='end',columns='st',values='prec').loc[:,st]
    assert (hourly.index.to_series().diff().dropna()==pd.Timedelta('1h')).all()
    return hourly
def obs(year):
    h=knmi(year);hr=h.clip(lower=0).rolling(6,min_periods=6).sum()*.1
    tim=pd.date_range(f'{year}-01-01',periods=365)
    y=np.stack([hr.reindex(tim+pd.Timedelta(hours=k)).values for k in [24,48]],axis=-1)
    if year==2018:
        ref=d['forecast_obs_tp_m'][365:].transpose(0,2,1).astype(float)*1000
        train=pd.read_csv('../models/thresholds.csv')
        rows=[]
        for i,lead in enumerate([24,48]):
            u=train[(train.lead==lead)&(train.rule=='original')&(train.country=='netherlands')].set_index('station_id').loc[st].q95_mm.to_numpy()
            r=np.maximum(ref[:,:,i],0)
            for lag in [-24,-6,-1,0,1,6,24]:
                obs=hr.reindex(tim+pd.Timedelta(hours=lead+lag)).values
                ok=np.isfinite(r+obs+u)
                delta=(obs-r)[ok]
                rows.append(dict(lead=lead,lag_h=lag,N=len(delta),stations=ok.any(0).sum(),
                      r=np.corrcoef(obs[ok],r[ok])[0,1],bias=delta.mean(),mae=abs(delta).mean(),
                      within_01=(abs(delta)<=.10001).mean(),agree_exceed=((r>u)==(obs>u))[ok].mean()))
        print(pd.DataFrame(rows).round(4).to_string(index=False))
        pd.DataFrame(rows).to_csv('timing.csv',index=False)
    return y
if __name__=='__main__':
    a=obs(2018);b=obs(2021)
    print('valid',np.isfinite(b).sum((0,1)))
    if 'timing' in sys.argv:quit()
    tim=pd.date_range('2021-01-01',periods=365)
    leads=[18,24,42,48];v=np.zeros((365,len(st),50,4),'f4');manifest=[]
    # The local 2021 archive is already reduced to the 30 original station cells.
    # Rebuild all observations, check both sets of targets, and derive the cell map
    # from the matching 2018 grid. Never overwrite the frozen station array.
    if Path('stations.npz').is_file():
        with np.load('stations.npz') as f:
            for label,expected in [('station_id',st),('leads',leads),('init',tim.values),
                                   ('obs_2018',a),('y_mm',b)]:
                np.testing.assert_array_equal(f[label],expected)
            assert f['tp_m'].shape==v.shape and np.isfinite(f['tp_m']).all()
        with np.load('fields/2018-01-01_18.npz') as f:
            rows=np.argmin(abs(f['lat'][:,None]-lat),axis=0)
            cols=np.argmin(abs(f['lon'][:,None]-lon),axis=0)
            sites=pd.DataFrame(dict(id=st,lat=lat,lon=lon,cell_lat=f['lat'][rows],cell_lon=f['lon'][cols]))
            sites.to_csv('sites.csv',index=False)
        manifest=pd.read_csv('sources.csv',dtype={'gen':str})
        assert len(manifest)==1460 and (manifest['bytes']>0).all()
        assert list(zip(manifest.day,manifest.h))==[(str(t.date()),h) for t in tim for h in leads]
        print('Both KNMI matrices, 2021 dates, station order, sites and 1,460 field records checked.')
        sys.exit(0)
    for i,day in enumerate(tim):
        for j,h in enumerate(leads):
            with np.load(f'fields/{day.date()}_{h}.npz') as f:
                assert f['h']==h and str(f['day'])==str(day.date()) and np.array_equal(f['member'],np.arange(1,51))
                rows=np.argmin(abs(f['lat'][:,None]-lat),axis=0)
                cols=np.argmin(abs(f['lon'][:,None]-lon),axis=0)
                v[i,:,:,j]=f['v'][:,rows,cols].T
                if i==0 and j==0:
                    sites=pd.DataFrame(dict(id=st,lat=lat,lon=lon,cell_lat=f['lat'][rows],cell_lon=f['lon'][cols]))
                    sites.to_csv('sites.csv',index=False)
                manifest.append({k:f[k].item() for k in ['day','h','url','size','gen','bytes','access']})
    pd.DataFrame(manifest).to_csv('sources.csv',index=False)
    assert np.isfinite(v).all()
    np.savez_compressed('stations.npz',tp_m=v,y_mm=b,station_id=st,leads=leads,init=tim.values,obs_2018=a)
