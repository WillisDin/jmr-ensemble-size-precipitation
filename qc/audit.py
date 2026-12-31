"""Run from anywhere. python audit.py PROJECT_ROOT NEW_RESULTS_DIR
Uses local only RMI/NOAA data slices plus the packaged EUPPBench evidence and archived scores.
"""
import sys
import pandas as pd,numpy as np
from pathlib import Path
from station_mask import mask
from record_mask import create
path=Path(__file__).resolve().parent
src=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=False,parents=True)
data=path/'data'
z=np.load(src/'evidence/belgium_steps24_48.npz')
ct=np.load(src/'evidence/official_reforecast_coordinates.npz')
ids=z['station_id']; names=z['station_name']
def save(rows,name):pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,float_format='%.12g')
mt=mask(data).set_index('station_id')
mt.reset_index().to_csv(out/'station_mask.csv',index=False,date_format='%Y-%m-%dT%H:%M:%S')
assert set(mt.index)==set(ids)
mask_rows=create(data)
mask_rows.to_csv(out/'record_mask.csv.gz',index=False,date_format='%Y-%m-%d',compression='gzip')
st=pd.read_csv(data/'synop_station.csv')
for j,c in enumerate(ids):
    if c==6590:continue
    locations=st[st.code==c].the_geom.str.extract(r'POINT \(([0-9.]+) ([0-9.]+)\)').astype(float).values
    assert np.any(np.max(np.abs(locations-[z['station_latitude'][j],z['station_longitude'][j]]),axis=1)<1.e-5)
# Local RMI data are a projection of its public 00 UTC SYNOP records.
rmi=pd.concat([pd.read_csv(data/f'rmi_{year}.csv.gz',parse_dates=['timestamp']) for year in range(1997,2020)],ignore_index=True)
assert (rmi.timestamp.dt.hour==0).all() and not rmi.duplicated(['timestamp','code']).any()
rmi=rmi[rmi.code.isin(ids)].copy()
assert (rmi.precip_quantity.dropna()>=0).all()
rmi['record']=1
def matrix(var):return rmi.pivot(index='timestamp',columns='code',values=var).reindex(columns=ids).sort_index()
records=matrix('record'); quantities=matrix('precip_quantity');ranges=matrix('precip_range')
eupp=pd.read_csv(data/'eupp_6h.csv.gz',index_col=0,parse_dates=True)
eupp.columns=eupp.columns.astype(int)
assert np.array_equal(ids,eupp.columns)
assert not eupp.index.duplicated().any()
assert len(eupp)==29215
yr=[]
for (code,y),g in rmi.groupby(['code',rmi.timestamp.dt.year]):
    yr.append(dict(station_id=code,year=y,records=len(g),quantity=g.precip_quantity.count(),range1=(g.precip_range==1).sum(),range2=(g.precip_range==2).sum(),other_period=(~g.precip_range.isin([1,2])&g.precip_quantity.notna()).sum(),positive=(g.precip_quantity>0).sum()))
save(yr,'rmi_annual')
# Neighbours are selected only by distance among other RMI-coded stations whose public
# SYNOP series extends to 1997-01-01. Exclude Luxembourg and the target itself.
la=np.deg2rad(z['station_latitude']);ln=np.deg2rad(z['station_longitude'])
dist=2*6371.0088*np.arcsin(np.sqrt(np.sin((la[:,None]-la)/2)**2+np.cos(la[:,None])*np.cos(la)*np.sin((ln[:,None]-ln)/2)**2))
def get_neighbours(j):
    match=np.array([c!=ids[j] and c!=6590 and mt.at[c,'synop_begin']<=pd.Timestamp('1997-01-01') for c in ids])
    return np.array([i for i in np.argsort(dist[j]) if match[i]][:3])
def q95(x):return np.quantile(x,.95,method='median_unbiased') if len(x) else np.nan
def view(mat):
    return records.reindex(mat.index).notna().values,quantities.reindex(mat.index).values,ranges.reindex(mat.index).values
def countset(v,record,q,r):
    obs=np.isfinite(q);match=np.isclose(v,q,atol=1.e-7,rtol=0)
    return dict(n=v.size,zeros=(v==0).sum(),positive=(v>0).sum(),no_record=(~record).sum(),quantity_null=(record&~obs).sum(),no_quantity=((~obs)).sum(),missing_quantity_eupp_zero=(~obs&(v==0)).sum(),missing_quantity_eupp_positive=(~obs&(v>0)).sum(),quantity=obs.sum(),range1=((r==1)&obs).sum(),range2=((r==2)&obs).sum(),other_range=(~np.isin(r,[1,2])&obs).sum(),amount_equal=match.sum(),range1_equal=(match&(r==1)).sum(),rmi_wet_eupp_zero=((q>0)&(v==0)).sum(),rmi_dry_eupp_wet=((q==0)&(v>0)).sum())
def maxzero(x):
    d=np.diff(np.r_[0,(x==0).astype('i1'),0])
    a=np.flatnonzero(d==1);b=np.flatnonzero(d==-1);i=np.argmax(b-a);return a[i],b[i]
def fmt(t):return str(t.date())
pre=[];group=[];run=[];coverage=[];effect=[];exceptions=[]
fe=pd.read_csv(data/'eupp_forecast_6h.csv.gz',index_col=0,parse_dates=True)
fe.columns=fe.columns.astype(int)
assert np.array_equal(ids,fe.columns) and len(fe)==2936
alltime=pd.concat([eupp,fe])
assert alltime.index.is_unique
# Unique verification dates (the two lead samples overlap by 729 days).
fmat=fe[(fe.index.hour==0)&(fe.index>='2017-01-02')&(fe.index<='2019-01-02')]
assert len(fmat)==731
fr,fq,fx=view(fmat)
ii=ids!=6590
save([dict(start='2017-01-02',end='2019-01-02',dates=731,stations=28,**countset(fmat.values[:,ii],fr[:,ii],fq[:,ii],fx[:,ii]))],'verification_unique')
# Cross-check history metadata and list the earliest record and first positive.
starts=[]
for j,c in enumerate(ids):
    series=eupp[c]; rr=rmi[(rmi.code==c)&rmi.precip_quantity.notna()]
    starts.append(dict(station_id=c,name=names[j],first_public_00_quantity=rr.timestamp.min(),first_public_00_positive=rr.loc[rr.precip_quantity>0,'timestamp'].min(),first_eupp_00_positive=series[(series.index.hour==0)&(series>0)].index.min(),first_eupp_any_positive=series[series>0].index.min(),all_hours_pre_series_n=(series.index<mt.at[c,'mask_end_exclusive']).sum(),all_hours_pre_series_positive=(series[series.index<mt.at[c,'mask_end_exclusive']]>0).sum()))
save(starts,'beginnings')
for k,h in enumerate([24,48]):
    dates=pd.DatetimeIndex(ct['valid_time'][:,:,k].ravel())
    tr=pd.DataFrame(z['reforecast_obs_tp_m'][:,:,k,:].reshape(-1,len(ids))*1000,columns=ids,index=dates).sort_index().loc['1997':'2016']
    assert len(tr)==4074 and np.isfinite(tr.values).all() and tr.index.is_unique
    np.testing.assert_allclose(eupp.loc[tr.index],tr,atol=1.e-10)
    te=pd.DataFrame(z['forecast_obs_tp_m'][:,k,:]*1000,columns=ids,index=pd.DatetimeIndex(z['forecast_time_ns'].astype('datetime64[ns]'))+pd.Timedelta(hours=h))
    assert len(te)==730 and np.isfinite(te.values).all()
    np.testing.assert_allclose(fe.loc[te.index],te,atol=1.e-10)
    for name,m in [('train',tr),('test',te)]:
        rec,q,r=view(m)
        assert int(np.isfinite(q).sum())==mask_rows.valid_time.isin(m.index).sum()
        assert int((np.isfinite(q)&(r==1)).sum())==(mask_rows.valid_time.isin(m.index)&(mask_rows.precip_range==1)).sum()
        discrepancy=(np.isfinite(q)&~np.isclose(m.values,q,rtol=0,atol=1.e-7))|(~np.isfinite(q)&(m.values>0))
        for i,j in zip(*np.where(discrepancy & (ids[None,:]!=6590))):
            exceptions.append(dict(lead=h,period=name,station_id=ids[j],name=names[j],valid_time=fmt(m.index[i]),eupp_mm=m.values[i,j],rmi_mm=q[i,j],rmi_record=rec[i,j],rmi_range=r[i,j]))
        for j,c in enumerate(ids):
            if c==6590: continue
            coverage.append(dict(lead=h,period=name,station_id=c,name=names[j],**countset(m.values[:,j],rec[:,j],q[:,j],r[:,j])))
        for scope,sites in [('all_RMI',ids!=6590),('RMI_starts_after_1997',mt.loc[ids,'mask_end_exclusive'].notna().values),('RMI_early',((ids!=6590)&mt.loc[ids,'mask_end_exclusive'].isna().values))]:
            group.append(dict(lead=h,period=name,scope=scope,**countset(m.values[:,sites],rec[:,sites],q[:,sites],r[:,sites])))
    rec,q,r=view(tr)
    for j,c in enumerate(ids):
        v=tr[c].values;w=te[c].values
        begin=mt.at[c,'mask_end_exclusive']
        cut=tr.index<begin
        assert not np.any(v[cut]!=0)
        assert not np.any(rec[cut,j])
        valid=(r[:,j]==1)&np.isfinite(q[:,j])
        pre.append(dict(lead=h,station_id=c,name=names[j],train_n=len(v),n_before=cut.sum(),zeros_before=(v[cut]==0).sum(),after_n=(~cut).sum(),after_wet=(v[~cut]>0).sum(),q95=q95(v),q95_after=q95(v[~cut]),test_n=len(w),test_events=(w>q95(v)).sum(),test_events_after=(w>q95(v[~cut])).sum(),explicit_6h_n=valid.sum() if c!=6590 else np.nan,q95_if_explicit_6h=q95(v[valid])))
        start,stop=maxzero(v)
        if stop-start<300:continue
        samp=tr.index[start:stop];neigh=get_neighbours(j)
        nr=tr.iloc[start:stop,neigh]
        nearq=quantities.reindex(samp).iloc[:,neigh]
        same=eupp[c].loc[samp[0]:samp[-1]+pd.Timedelta(hours=18)]

        hist=dict(lead=h,station_id=c,name=names[j],start=fmt(samp[0]),end=fmt(samp[-1]),n_sampled=len(samp),pre_series=cut[start:stop].sum(),nearest=ids[neigh[0]],km=dist[j,neigh[0]],nearest_wet=(nr.iloc[:,0]>0).sum(),three_nearest=' '.join(map(str,ids[neigh])),any_wet=(nr>0).any(axis=1).sum(),all_wet=(nr>0).all(axis=1).sum(),nearest_rmi_n=nearq.iloc[:,0].count(),nearest_rmi_wet=(nearq.iloc[:,0]>0).sum(),rmi_records=rec[start:stop,j].sum() if c!=6590 else np.nan,rmi_quantities=np.isfinite(q[start:stop,j]).sum() if c!=6590 else np.nan,rmi_wet=(q[start:stop,j]>0).sum() if c!=6590 else np.nan)
        for hour in [0,6,12,18]:
            d=same[same.index.hour==hour]
            hist[f'all_days_{hour:02}_n']=len(d);hist[f'all_days_{hour:02}_wet']=(d>0).sum()
            x=eupp.loc[samp+pd.Timedelta(hours=hour),c];hist[f'sampled_{hour:02}_wet']=(x>0).sum()
        run.append(hist)
    # Keep archived scores fixed and delete only Belgian verification cases failing each stated rule.
    a=pd.read_parquet(src/'results'/f'step{h}_augmented_scores.parquet')
    b=a[a.country=='belgium'].sort_values(['date','station']);jj=sorted(b.station.unique())
    assert len(jj)==29
    scores=b.pivot(index='date',columns='station',values='obs_mm').reindex(index=te.index,columns=jj)
    np.testing.assert_allclose(scores.values,te.values,atol=1.e-8)
    rec,q,r=view(te);obs=np.isfinite(q)
    good=(r==1)&obs
    for rule,keep in [('all',np.ones_like(good)),('RMI_quantity',obs),('RMI_range1',good),('RMI_range1_and_same_amount',good&np.isclose(q,te.values,atol=1.e-7,rtol=0)),('omit_RMI28',np.zeros_like(good)),('omit_file29',np.zeros_like(good))]:
        if rule!='omit_file29':keep[:,ids==6590]=True
        keep0=pd.Series(True,index=a.index)
        keep0.loc[b.index]=keep.ravel()
        g=a[keep0]
        effect.append(dict(lead=h,rule=rule,n=len(g),dropped=len(a)-len(g),stations=g.station.nunique(),delta_adjusted=(g.m2_twcrps_mm-g.raw_twcrps_fair_mm).mean(),delta_empirical=(g.m2_twcrps_mm-g.raw_twcrps_empirical_mm).mean(),delta_crps=(g.m2_crps_mm-g.raw_crps_fair_mm).mean()))
for name,rows in [('coverage_by_station',coverage),('coverage_summary',group),('threshold_sensitivity',pre),('long_runs',run),('score_sensitivity',effect),('amount_exceptions',exceptions)]:save(rows,name)
# NOAA ISD independent archive sample. Reported hours are checked, not inferred.
# Count one record per timestamp regardless of report duplicates. Distinguish
# stated 6-h periods from numeric, passed-quality, nontrace amounts.
noaa=[]
for p in sorted(data.glob('noaa_*.csv.gz')):
    y,c=map(int,p.name.split('.')[0].split('_')[1:])
    d=pd.read_csv(p,dtype=str,parse_dates=['DATE'])
    for hour in [0,6,12,18]:
        x=d[d.DATE.dt.hour==hour]
        aa=x.melt(id_vars='DATE',value_vars=['AA1','AA2','AA3','AA4']).dropna(subset=['value'])
        fields=aa.value.str.split(',',expand=True).reindex(columns=[0,1,2,3])
        aa['period']=fields[0];aa['mm']=pd.to_numeric(fields[1],errors='coerce')/10
        sel=(aa.period=='06')&aa.mm.lt(999.9)&fields[2].eq('9')&fields[3].isin(['1','5'])
        u=aa.loc[sel].groupby('DATE').mm.agg(['min','max'])
        u=u[u['min']==u['max']]
        row=dict(year=y,station_id=c,hour=hour,reports=x.DATE.nunique(),period6=aa[aa.period=='06'].DATE.nunique(),period12=aa[aa.period=='12'].DATE.nunique(),restricted6=len(u),restricted_wet6=(u['min']>0).sum())
        numeric=(aa.period=='06')&aa.mm.lt(999.9)
        row.update(AA6_numeric=aa[numeric].DATE.nunique(),AA6_missing9999=aa[(aa.period=='06')&fields[1].eq('9999')].DATE.nunique(),AA6_numeric_pos=aa[numeric&aa.mm.gt(0)].DATE.nunique())
        if hour==0 and c!=6590:
            subset=rmi[(rmi.code==c)&(rmi.timestamp.dt.year==y)].set_index('timestamp')
            row.update(rmi_00_rows=len(subset),rmi_00_quantity=subset.precip_quantity.count())
            matched=subset.loc[subset.precip_quantity.notna()].join(u[['min']],how='inner')
            row.update(rmi_noaa_pairs=len(matched),rmi_range2_and_noaa6=(matched.precip_range==2).sum(),rmi_equal_noaa6=np.isclose(matched.precip_quantity,matched['min']).sum(),rmi_within_01_noaa6=((matched.precip_quantity-matched['min']).abs()<=.100001).sum())
        if y<=2018:
            times=alltime.loc[str(y),c]
            times=times[times.index.hour==hour]
            both=times.to_frame('eupp').join(u[['min']],how='inner')
            if hour==0:
                for kk,hh in enumerate([24,48]):
                    ts=pd.DatetimeIndex(ct['valid_time'][:,:,kk].ravel()) if y<=2016 else pd.DatetimeIndex(z['forecast_time_ns'].astype('datetime64[ns]'))+pd.Timedelta(hours=hh)
                    ww=both[both.index.isin(ts)]
                    row[f'target{hh}_pairs']=len(ww)
                    row[f'target{hh}_eupp_zero_noaa_positive']=((ww.eupp==0)&(ww['min']>0)).sum()
                    row[f'target{hh}_eupp_zero_noaa_ge1mm']=((ww.eupp==0)&(ww['min']>=1.)).sum()
            row.update(eupp_valid=times.count(),eupp_positive=(times>0).sum(),eupp_noaa_pairs=len(both),eupp_zero_noaa_positive=((both.eupp==0)&(both['min']>0)).sum())
        noaa.append(row)
assert len(noaa)==27*4
save(noaa,'noaa_check')
print(pd.DataFrame(group).query("scope=='all_RMI'").to_string(index=False))
print(pd.DataFrame(effect).to_string(index=False))
