"""Reconstruct KNMI 1800–0000 UTC amounts, preserving the original 2021 comparison."""
import argparse,re
from pathlib import Path
import numpy as np
import pandas as pd
from historic import CODES

def sites(base):
    c=pd.read_csv(base/'external/reference/sites.csv').rename(columns={'id':'station_id'})
    a=pd.read_csv(base/'models/thresholds.csv').query("country=='netherlands' and rule=='original'")
    q=a.pivot(index='station_id',columns='lead',values='q95_mm').rename(columns={24:'q24_mm',48:'q48_mm'})
    assert len(c)==len(q)==30 and set(c.station_id)==set(q.index)
    c=c[['station_id','lat','lon']].join(q,on='station_id')
    assert c.q24_mm.isna().equals(c.q48_mm.isna()) and c.q24_mm.notna().sum()==28
    c['source']='EUPPBench'
    return c

def metadata(file):
    text=file.read_text()
    assert '# STN,YYYYMMDD,HH,' in text and 'Hourly precipitation' in text and '0.1 mm' in text
    items=re.findall(r'^# (\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(.+?) *$',text,flags=re.M)
    return pd.DataFrame(items,columns=['station_id','lon','lat','alt','name']).astype({'station_id':int,'lon':float,'lat':float,'alt':float})

def hour_data(file, first, last):
    a=pd.read_csv(file,skipinitialspace=True,comment='#',header=None,names=['station_id','ymd','hour','rh'],dtype={'station_id':'int32','ymd':'int32','hour':'int8','rh':'float64'})
    if a.empty:
        return pd.DataFrame(index=pd.date_range(first,last,freq='D'),dtype=float)
    assert a.hour.between(1,24).all()
    rh=a.rh.dropna().values
    assert np.equal(rh,np.round(rh)).all() and (rh>=-1).all()
    # KNMI day d, hours 19–24, cover 1800 on day d through 0000 on day d+1.
    b=a.loc[a.hour.between(19,24)].copy()
    b['date']=pd.to_datetime(b.ymd.astype(str),format='%Y%m%d')+pd.Timedelta(days=1)
    # The daily endpoint of some downloads extends beyond the requested month.
    b=b[b.date.between(first,last)]
    assert not b.duplicated(['date','station_id','hour']).any()
    b['rh']=b.rh.clip(lower=0)
    y=b.groupby(['date','station_id']).rh.sum(min_count=6).unstack('station_id')*.1
    return y.reindex(pd.date_range(first,last,freq='D'))

def counts(y,codes,dt):
    a=y.reindex(index=dt,columns=codes).count()
    return a

def reconstruct(cache,base):
    network=sites(base)
    data=[];audit=[]
    for d in pd.date_range('2019-01-01','2023-01-01',freq='MS'):
        src=cache/f'{d:%Y%m}.txt'
        m=metadata(src)
        z=network.merge(m,on='station_id',how='left',validate='one_to_one')
        np.testing.assert_allclose(z.lat_x,z.lat_y,rtol=0,atol=.00001)
        np.testing.assert_allclose(z.lon_x,z.lon_y,rtol=0,atol=.00001)
        last=d+pd.offsets.MonthEnd(0) if d.year<2023 else d
        data.append(hour_data(src,d+pd.Timedelta(days=1),last+pd.Timedelta(days=1)))
        audit.append(m)
    catalog=pd.concat(audit).drop_duplicates().sort_values('station_id').reset_index(drop=True)
    assert not catalog.duplicated('station_id').any()
    y=pd.concat(data).reindex(columns=catalog.station_id)
    assert y.index.equals(pd.date_range('2019-01-02','2023-01-02'))
    s=network.dropna().copy()
    original=set(network.station_id)
    c=catalog.loc[~catalog.station_id.isin(original)].copy().set_index('station_id')
    init=pd.date_range('2019-01-01','2022-12-31')
    for lead in (24,48):
        c[f'n{lead}']=counts(y,c.index,init+pd.Timedelta(hours=lead))
    candidate=c.index[c[['n24','n48']].min(axis=1)>=.9*len(init)]
    assert set(candidate)<=set(CODES), "Additional candidate codes need a historical screen."
    history=pd.concat([hour_data(cache/'hist'/f'h{yr}.txt',pd.Timestamp(yr,1,1),pd.Timestamp(yr,12,31)) for yr in range(1997,2017)]).reindex(columns=CODES)
    assert history.index.equals(pd.date_range('1997-01-01','2016-12-31'))
    c['historical_n']=history.count().astype('Int64')
    c['historical_fraction']=c.historical_n/len(history)
    c['first_historical_end']=pd.Series({k:v.first_valid_index() for k,v in history.items()})
    c['decision']='coverage_2019_2022'
    c.loc[candidate,'decision']='coverage_1997_2016'
    extra=c.loc[candidate]
    eligible=extra.index[extra.historical_n>=.9*len(history)]
    for k in eligible:
        q=np.quantile(history[k].dropna().values,.95,method='median_unbiased')
        s.loc[s.index.max()+1]=[k,c.loc[k,'lat'],c.loc[k,'lon'],q,q,'new']
        c.loc[k,'decision']='include'
    return s,y.reindex(columns=s.station_id),c.reset_index()

def checks(s,y,base):
    records=[]
    z=base/'external/stations.npz'
    if z.is_file():
        with np.load(z) as a:
            indices=[list(a['station_id']).index(k) for k in s.station_id]
            old=a['y_mm'][:,indices]
    for yr in range(2019,2023):
        initial=pd.date_range(f'{yr}-01-01',f'{yr}-12-31')
        for j,lead in enumerate([24,48]):
            dates=initial+pd.Timedelta(hours=lead)
            arr=y.loc[dates].to_numpy()
            q=s[f'q{lead}_mm'].to_numpy()
            item=dict(initialization_year=yr,lead=lead,days=len(initial),stations=len(s),valid=int(np.isfinite(arr).sum()),missing=int(np.isnan(arr).sum()),above=int((arr>q).sum()),above_epsilon=int(((arr-q)>1.e-9).sum()),mean_mm=np.nanmean(arr),min_days_per_site=int(np.isfinite(arr).sum(0).min()),min_sites_per_day=int(np.isfinite(arr).sum(1).min()))
            if yr==2021:
                b=pd.read_csv(base/'external/reference/qc.csv').query('archive=="WB2021" and lead==@lead and fit=="frozen" and mode=="plan"').iloc[0]
                assert item['valid']==b.eligible and item['above']==b.exceed
                assert np.isclose(item['mean_mm'],b.mean_obs,atol=1e-12,rtol=0)
                if z.is_file():
                    np.testing.assert_array_equal(arr,old[:,:,j])
                    print('2021 lead',lead,'all',arr.size,'amounts and missing-value indicators matched the archived station array')
            records.append(item)
    return pd.DataFrame(records)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('cache',type=Path)
    p.add_argument('destination',type=Path)
    a=p.parse_args()
    s,y,c=reconstruct(a.cache,a.archive)
    qc=checks(s,y,a.archive)
    results=a.destination/'results'; private=a.destination/'private'
    for path in (results,private):path.mkdir(exist_ok=False,parents=True)
    s.to_csv(results/'sites.csv',index=False)
    qc.to_csv(results/'coverage.csv',index=False,float_format='%.14g')
    c.to_csv(results/'candidates.csv',index=False,float_format='%.12g')
    obs=y.rename_axis(index='date',columns='station_id').stack().rename('y_mm').reset_index()
    obs=obs[['station_id','date','y_mm']].sort_values(['date','station_id']).reset_index(drop=True)
    assert len(obs)==len(y)*len(s)
    obs.to_csv(private/'observations.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    print(qc.to_string(index=False))
    print(c.loc[c.historical_n.notna()].to_string(index=False))
if __name__=='__main__':main()
