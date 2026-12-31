"""Offline paired case study. python case_diagnostics.py DATA_DIR RESULTS_DIR"""
from pathlib import Path
import sys
import numpy as np,pandas as pd
from scipy.ndimage import minimum_filter
p,out=map(Path,sys.argv[1:]);out.mkdir(exist_ok=True,parents=True)
z=np.load(p/'case_fields.npz')
meta=pd.read_csv(p/'case_stations.csv')
scores=pd.read_csv(p/'case_scores.csv')
def save(rows,filename):
    pd.DataFrame(rows).to_csv(out/filename,index=False,float_format='%.12g')
def stamp(t):return str(t.astype('datetime64[h]'))
def anchor(era,ref):
    # Deepest 11x11 local minimum in a regional interior, not global minimum.
    lat,lon=era['latitude'],era['longitude']
    for tm,s in zip(era['time'],era['msl']):
        good=(s==minimum_filter(s,11))&(s<101000)&(lat[:,None]>46)&(lat[:,None]<59)&(lon[None,:]>-6)&(lon[None,:]<18)
        cy,cx=np.nonzero(good);k=np.argmin(s[cy,cx])
        track.append(dict(date=ref,utc=stamp(tm),latitude=lat[cy[k]],longitude=lon[cx[k]],mslp_hPa=s[cy[k],cx[k]]/100.,local_minima=len(cy)))
def summary(s,label,ref,h):
    if not len(s):return
    d=s.delta_tw_mm
    sums.append(dict(date=ref,lead=h,domain=label,n=len(s),obs_mean_mm=s.obs_mm.mean(),raw_mean_mm=s.ens_mean_mm.mean(),
       obs_events=s.event_q95.sum(),raw_expected=s.raw_probability.sum(),m2_expected=s.m2_probability.sum(),
       n_damped=(s.raw_probability>s.m2_probability).sum(),raw_exceedance_probability_mean=s.raw_probability.mean(),
       m2_exceedance_probability_mean=s.m2_probability.mean(),brier_empirical_raw=((s.raw_probability-s.event_q95)**2).mean(),
       brier_m2=((s.m2_probability-s.event_q95)**2).mean(),sum_delta_tw_mm=d.sum(),mean_delta_tw_mm=d.mean(),
       sum_delta_tw_exceed_mm=d[s.event_q95==1].sum(),sum_delta_tw_nonexceed_mm=d[s.event_q95==0].sum(),
       sum_delta_tw_vs_empirical_mm=(s.m2_twcrps_mm-s.raw_twcrps_empirical_mm).sum(),n_delta_positive=(d>0).sum(),
       n_above_all_members=(s.obs_mm>s.ens_max_mm).sum()))
def hourly(ref,ids):
    a=pd.read_csv(p/('knmi_'+ref.replace('-','')+'_48h.txt'),comment='#',skipinitialspace=True,
                  names=['code','ymd','hour','RH','T','P','DD','FH','WW'])
    a['utc']=pd.to_datetime(a.ymd.astype(str),format='%Y%m%d')+pd.to_timedelta(a.hour,unit='h')
    a['precip_mm']=a.RH.clip(lower=0)/10.
    a['trace']=a.RH.eq(-1);a['temperature_C']=a['T']/10.;a['pressure_hPa']=a.P/10.
    a=a[a.code.isin(ids) & (a.utc>pd.Timestamp(ref)-pd.Timedelta(days=1)) & (a.utc<=pd.Timestamp(ref)+pd.Timedelta(days=1))]
    assert not a.duplicated(['code','utc']).any() and a.utc.nunique()==48
    g=a.groupby('utc')
    y=g.agg(stations=('precip_mm','count'),precip_mm=('precip_mm','mean'),temp_C=('temperature_C','mean'),
        n_temp=('temperature_C','count'),mslp_hPa=('pressure_hPa','mean'),n_mslp=('pressure_hPa','count'),trace=('trace','sum')).reset_index()
    y['date']=ref
    hrows.extend(y.to_dict('records'))
    return a
assoc=[];sums=[];series=[];track=[];station_rows=[];member_rows=[];reanalysis=[];hrows=[];cross=[]
for i,dt in enumerate(z['dates']):
    ref=stamp(dt)[:10];era=np.load(p/f'era5_{ref}.npz');anchor(era,ref)
    base=scores[scores.date==ref].merge(meta,on=['country','station'],validate='many_to_one')
    st=base[base.country=='netherlands'].drop_duplicates('station').sort_values('station')
    hourly_nl=hourly(ref,st.station_id)
    assert base.loc[base.lead==24,'station'].tolist()==base.loc[base.lead==48,'station'].tolist()
    for j,h in enumerate(z['leads']):
        s=base[base.lead==h].copy()
        idx=s.station.to_numpy()
        y=np.maximum(z['obs_m'][i,j][:,idx].astype(float)*1000,0)
        x=1000*z['ens_m'][i,j][:,idx,:].astype(float)
        assert np.nanmin(x)>-0.1 and np.isfinite(x).all()
        x=np.maximum(x,0)
        np.testing.assert_allclose(y[3],s.obs_mm,atol=1e-6,rtol=0)
        np.testing.assert_allclose((x[3]>s.q95_mm.to_numpy()[:,None]).mean(1),s.raw_probability,atol=1e-10,rtol=0)
        np.testing.assert_array_equal(y[3]>s.q95_mm.to_numpy(),s.event_q95)
        m=np.maximum(x[3],s.q95_mm.to_numpy()[:,None]);n=m.shape[1]
        raw=np.abs(m-np.maximum(y[3],s.q95_mm.to_numpy())[:,None]).mean(1)-(np.sort(m,axis=1)*(2*np.arange(n)-n+1)).sum(1)/(n*(n-1))
        np.testing.assert_allclose(raw,s.raw_twcrps_fair_mm,atol=1e-9,rtol=0)
        s['ens_mean_mm']=x[3].mean(1);s['ens_max_mm']=x[3].max(1)
        s['delta_tw_mm']=s.m2_twcrps_mm-s.raw_twcrps_fair_mm
        s['delta_p']=s.m2_probability-s.raw_probability
        s['init_utc']=stamp(z['init'][i,j])
        station_rows.extend(s.to_dict('records'))
        summary(s,'all',ref,h)
        for name,g in s.groupby('country'):summary(g,name,ref,h)
        bn=s[s.country.isin(['belgium','netherlands'])]
        summary(bn,'BE_NL',ref,h)
        summary(bn[~bn.station_id.isin([6438,6590])],'BE_NL_without_6438_6590',ref,h)
        # Only Dutch stations are used for the raw seven-window temporal comparison.
        loc=s.country.eq('netherlands').to_numpy()
        assert np.isfinite(y[:,loc]).all()
        observed=y[:,loc].mean(axis=1);forecast=x[:,loc,:].mean(axis=1)
        assert forecast.shape==(7,51)
        for k,offset in enumerate(z['offsets']):
            end=dt+np.timedelta64(int(offset),'h')
            values=forecast[k]
            series.append(dict(date=ref,lead=h,init_utc=stamp(z['init'][i,j]),end_utc=stamp(end),offset_h=offset,
                step_h=h+offset,n=loc.sum(),obs_mm=observed[k],ens_mean_mm=values.mean(),
                q10_mm=np.quantile(values,.1),q90_mm=np.quantile(values,.9),ens_min_mm=values.min(),ens_max_mm=values.max(),
                members_peaking=(forecast.argmax(0)==k).sum(),members_below_obs=(values<observed[k]).sum()))
            if j==0:
                a=hourly_nl[(hourly_nl.utc>pd.Timestamp(end)-pd.Timedelta(hours=6))&(hourly_nl.utc<=pd.Timestamp(end))]
                group=a.groupby('code')
                ids=s.station_id[loc]
                q=group.precip_mm.sum(min_count=6).reindex(ids).to_numpy()
                unclean=group.RH.sum(min_count=6).reindex(ids).to_numpy()/10
                trace=group.trace.sum().reindex(ids).to_numpy()
                np.testing.assert_allclose(unclean,1000*z['obs_m'][i,j,k,idx[loc]],rtol=0,atol=1e-7)
                gap=q-y[k,loc]
                assert np.isfinite(gap).all()
                cross.append(dict(date=ref,end_utc=stamp(end),offset_h=offset,valid=np.isfinite(gap).sum(),all=loc.sum(),
                    direct_code_exact=np.isclose(unclean,1000*z['obs_m'][i,j,k,idx[loc]],atol=1e-7,rtol=0).sum(),trace_hours=trace.sum(),trace_windows=(trace>0).sum(),mean_knmi_zero_mm=np.mean(q),mean_knmi_upper_mm=np.mean(q+0.05*trace),mean_eupp_mm=np.nanmean(y[k,loc][np.isfinite(q)]),
                    mean_abs_gap_mm=np.nanmean(abs(gap)),max_abs_gap_mm=np.nanmax(abs(gap))))
        for l,v in enumerate(forecast.T):
            member_rows.append(dict(date=ref,lead=h,member=l,obs_peak_offset=z['offsets'][observed.argmax()],
                peak_offset=z['offsets'][v.argmax()],prev_mm=v[2],target_mm=v[3],next_mm=v[4],
                obs_prev_mm=observed[2],obs_target_mm=observed[3],obs_next_mm=observed[4]))
        for country in ['netherlands','belgium']:
            w=s.country.eq(country).to_numpy();ids=idx[w]
            glat=s.grid_lat.to_numpy()[w];glon=s.grid_lon.to_numpy()[w]
            iy=np.abs(era['latitude'][:,None]-glat).argmin(0);ix=np.abs(era['longitude'][:,None]-glon).argmin(0)
            np.testing.assert_allclose(era['latitude'][iy],glat,atol=.0001)
            np.testing.assert_allclose(era['longitude'][ix],glon,atol=.0001)
            for r,t in enumerate(era['time']):
                offset=int((t-dt).astype(int));water=era['tcwv'][r,iy,ix]
                row=dict(date=ref,lead=h,country=country,n=w.sum(),offset_h=offset,utc=stamp(t),
                   era5_tcwv_kg_m2=water.mean(),era5_t2m_C=era['t2m'][r,iy,ix].mean()-273.15,
                   era5_mslp_hPa=era['msl'][r,iy,ix].mean()/100.,era5_u10_ms=era['u10'][r,iy,ix].mean(),
                   era5_v10_ms=era['v10'][r,iy,ix].mean())
                if offset in z['offsets']:
                    k=list(z['offsets']).index(offset)
                    pred=z['tcwv'][i,j,k,ids,:].astype(float).mean(axis=0)
                    tmp=z['t2m'][i,j,k,ids].astype(float)
                    assert np.isfinite(pred).all()
                    row.update(ens_tcwv_kg_m2=pred.mean(),ens_tcwv_error=pred.mean()-water.mean(),
                        members_tcwv_above=int((pred>water.mean()).sum()),obs_temp_reported_n=np.isfinite(tmp).sum(),
                        obs_temp_C=np.nanmean(tmp)-273.15)
                reanalysis.append(row)
        # Forecast water vapour is diagnosed separately from the predictors used in M2.
        ix=idx[loc]
        moisture=z['tcwv'][i,j,2,ix,:].astype(float).mean(0)
        for a,v in zip(member_rows[-51:],moisture):
            a['tcwv_18_kg_m2']=v
        ranks=pd.DataFrame(dict(water=moisture,target=forecast[3],change=forecast[3]-forecast[2])).rank()
        assoc.append(dict(date=ref,lead=h,stations=len(ix),members=51,rho_tcwv18_precip=ranks.water.corr(ranks.target),
                          rho_tcwv18_shift=ranks.water.corr(ranks.change)))
save(assoc,'dutch_member_associations.csv')
save(track,'era5_lows.csv');save(series,'dutch_windows.csv');save(member_rows,'dutch_members.csv')
save(sums,'target_domain.csv');save(station_rows,'target_station.csv')
save(reanalysis,'era5_diagnostics.csv');save(hrows,'knmi_hourly.csv');save(cross,'knmi_check.csv')
