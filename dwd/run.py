"""Rebuild six-hour precipitation, thresholds, and overlap checks from station files."""
from pathlib import Path
import sys, zipfile
import numpy as np
import pandas as pd
from fetch import URL
HERE=Path(__file__).resolve().parent

def outcsv(x,dest,name):
    x.to_csv(dest/(name+'.csv'),index=False,float_format='%.12g')

dates=pd.date_range('1997-01-01','2023-01-02')
hours=pd.date_range('1996-12-29','2023-01-03 23:00',freq='h')
codes=pd.Index((((hours.year.astype('int64')*100+hours.month)*100+hours.day)*100+hours.hour))
ends=hours.get_indexer(dates)
train=dates.year<=2016
test=(dates.year>=2017)&(dates.year<=2022)
old=dates.year>=2017
offsets=(-24,-6,-1,0,1,6,24)
leads=(24,48)
def nearest(x):
    return np.ceil(4*np.asarray(x)-.5)/4

def read(src,name,station_id,lat,lon):
    with zipfile.ZipFile(src/name) as z:
        def field(start):
            f,=[n for n in z.namelist() if n.startswith(start) and n.endswith('.txt')]
            return z.open(f)
        t=pd.read_csv(field('produkt'),sep=';',skipinitialspace=True, usecols=[0,1,2,3])
        info=field('Metadaten_Parameter').read().decode('latin1').splitlines()
        params=[r.split(';') for r in info if ';R1;'in r]
        assert params and all(r[6]=='mm' and 'UTC'in r[8] for r in params),station_id
        geo=pd.read_csv(field('Metadaten_Geographie'),sep=';',skipinitialspace=True,encoding='latin1')
    assert t.STATIONS_ID.eq(station_id).all() and not t.MESS_DATUM.duplicated().any()
    assert (t.R1.ge(0)|t.R1.eq(-999)).all(),station_id
    assert np.allclose(t.R1*10,np.rint(t.R1*10))
    geo=geo.loc[(geo.von_datum<=20230102)&(geo.bis_datum.fillna(99999999)>=20170101)]
    assert len(geo),station_id
    y,x=geo['Geogr.Breite'].values,geo['Geogr.Laenge'].values
    maxdist=np.max(111.2*np.hypot(y-lat,(x-lon)*np.cos(np.deg2rad(lat))))
    mismatch=((nearest(y)!=nearest(lat))|(nearest(x)!=nearest(lon))).any()
    obs=t.set_index('MESS_DATUM').reindex(codes)
    mm=obs.R1.values
    valid=mm>=0
    scaled=np.where(valid,np.rint(mm*10),np.nan)
    q=obs.QN_8.values
    assert set(q[valid])<={1,3,5,10,7,9,8,2},(station_id,set(q[valid]))
    # All six reports must be present. Sum in integral tenths, then convert to mm.
    idx=ends[:,None]+np.arange(-5,1)
    yy={lag:scaled[idx+lag].sum(axis=1)/10 for lag in offsets}
    y_auto=np.where((q[idx]==3).all(axis=1),yy[0],np.nan)
    a=idx[old]
    counts=dict(absent=int(np.isnan(mm[a]).sum()),missing=int((mm[a]==-999).sum()),formal=int(((q[a]==1)&valid[a]).sum()),
                automatic=int(((q[a]==3)&valid[a]).sum()),valid=int(valid[a].sum()),
                automatic_cases=int(np.isfinite(y_auto[old]).sum()))
    return yy,y_auto,dict(distance_km=maxdist,other_cell=bool(mismatch),**counts)

def run(root,src,dest,out):
    assert not dest.exists() and not out.exists()
    dest.mkdir(parents=True);out.mkdir(parents=True)
    e=root/'package/inputs_local/evidence'
    original=np.load(e/'germany_steps24_48.npz')
    ids=original['station_id'].astype(int)
    geo={int(i):(lat,lon)for i,lat,lon in zip(ids,original['station_latitude'],original['station_longitude'])}
    coord=np.load(e/'official_reforecast_coordinates.npz')
    assert np.array_equal(coord['step'][coord['selected_step_indices']],leads)
    calendar={}
    for j,h in enumerate(leads):
        d=pd.DatetimeIndex(coord['valid_time'][:,:,j].ravel())
        v=d[(d.year>=1997)&(d.year<=2016)].sort_values()
        assert len(v)==4074 and v.is_unique
        calendar[h]=dates.get_indexer(v)
        assert calendar[h].min()>=0
    th=pd.read_csv(root/'models/thresholds.csv').query("country=='germany' and rule=='original' and used").pivot(index='station_id',columns='lead',values='q95_mm')
    assert len(th)==47
    inv=pd.read_csv(HERE/'inventory.csv').set_index('station_id')
    add=inv.loc[(~inv.index.isin(ids))&(inv['first']<=19970101)&(inv['last']>=20230102)&inv.lat.between(47.4,53.44)&inv.lon.between(6.5,14.9)]
    assert len(add)==59
    meta=[]; tables=[]; sources=[];cache={};autos={}; history={}
    for i in list(th.index)+list(add.index):
        group='original' if i in th.index else 'new'
        row=inv.loc[i];lat,lon=geo[i] if i in th.index else (row.lat,row.lon)
        yy,auto,loc=read(src,row.archive,i,lat,lon)
        v=yy[0]
        history[i]=v
        hist=int(np.isfinite(v[train]).sum())
        ver=int(np.isfinite(v[test]).sum())
        counts={h:int(np.isfinite(v[calendar[h]]).sum()) for h in leads}
        include=group=='original' or min(hist/train.sum(),ver/test.sum(),min(counts.values())/4074)>=.9
        q={h:float(np.nanquantile(v[calendar[h]],.95,method='median_unbiased'))for h in leads}
        use={h:float(th.at[i,h]) if group=='original' else q[h] for h in leads}
        tables.append(dict(station_id=i,group=group,lat=lat,lon=lon,hist=hist,test=ver,hist24=counts[24],hist48=counts[48],
            q24_dwd=q[24],q48_dwd=q[48],keep=include,**loc))
        sources.append(dict(station_id=i,url=URL+row.archive,bytes=(src/row.archive).stat().st_size))
        if include:
            cache[i]=yy;autos[i]=auto
            meta.append(dict(station_id=i,lat=lat,lon=lon,group=group,q95_24=use[24],q95_48=use[48]))
        if len(tables)%10==0:print('Processed',len(tables),flush=True)
    tab=pd.DataFrame(meta)
    outcsv(tab,dest,'sites');outcsv(pd.DataFrame(tables),dest,'selection');outcsv(pd.DataFrame(sources),dest,'sources')
    np.savez_compressed(out/'obs.npz',station_id=tab.station_id.to_numpy(),dates=dates[old].values.astype('datetime64[D]'),
            y_mm=np.stack([x[0][old]for x in cache.values()],axis=1),y_auto_mm=np.stack([x[old]for x in autos.values()],axis=1))
    # Additional site histories and calendars are sufficient to recompute the thresholds.
    np.savez_compressed(out/'history.npz',station_id=np.array(list(history)),dates=dates.values.astype('datetime64[D]'),
            y_mm=np.stack(list(history.values()),axis=1),indices24=calendar[24],indices48=calendar[48])
    grid=[]
    original_sites=pd.read_csv(root/'models/thresholds.csv').query("rule=='original' and lead==24 and used")
    for c,k in original_sites.groupby('country'):
        z=np.load(e/(c+'_steps24_48.npz'))
        for i,lat,lon in zip(z['station_id'],z['station_latitude'],z['station_longitude']):
            if i in set(k.station_id):
                grid.append(dict(country=c,station_id=i,lat_cell=nearest(lat),lon_cell=nearest(lon)))
    assert len(grid)==116
    for r in tab[tab['group']=='new'].itertuples():
        grid.append(dict(country='additional',station_id=r.station_id,lat_cell=nearest(r.lat),lon_cell=nearest(r.lon)))
    outcsv(pd.DataFrame(grid),dest,'grid')
    print(tab.groupby('group').size(),flush=True)
    timing=[];matches=[]
    for j,h in enumerate(leads):
        valid_time=original['forecast_time_ns'].astype('datetime64[ns]')+np.timedelta64(h,'h')
        target=dates.get_indexer(valid_time);assert target.min()>=0
        original_ref=original['forecast_obs_tp_m'][:,j,:].astype(float)*1000
        ixs=[int(np.where(ids==i)[0][0])for i in th.index]
        ref=np.maximum(0,original_ref[:,ixs])
        for lag in offsets:
            x=np.stack([cache[i][lag][target]for i in th.index],axis=1)
            sel=np.isfinite(ref+x)
            deltas=(x-ref)[sel]
            row=dict(lead=h,lag_h=lag,n=int(sel.sum()),n_reference=int(np.isfinite(ref).sum()),n_dwd=int(np.isfinite(x).sum()),
                     corr=np.corrcoef(x[sel],ref[sel])[0,1],mae_mm=abs(deltas).mean(),bias_mm=deltas.mean(),
                     within_01=int((abs(deltas)<=.10001).sum()),exact=int((abs(deltas)<.00001).sum()))
            timing.append(row)
            if lag==0:
                for k,i in enumerate(th.index):
                    a=sel[:,k];delta=x[a,k]-ref[a,k]
                    matches.append(dict(lead=h,station_id=i,n=int(a.sum()),corr=np.corrcoef(x[a,k],ref[a,k])[0,1],mae_mm=abs(delta).mean(),bias_mm=delta.mean()))
    outcsv(pd.DataFrame(timing),dest,'timing');outcsv(pd.DataFrame(matches),dest,'overlap')
    print(pd.DataFrame(timing).round(5).to_string(index=False))
if __name__=='__main__':run(*[Path(s).resolve()for s in sys.argv[1:]])
