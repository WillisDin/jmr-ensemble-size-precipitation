"""Post-hoc sensitivity checks on archived EUPPBench scores. No model refits.
Run: python tests.py PROJECT_ROOT NEW_OUTPUT_FOLDER
Dependencies numpy, pandas, pyarrow. Score differences use M2 minus adjusted RAW.
"""
from pathlib import Path
import sys, numpy as np,pandas as pd
from math import ceil
root=Path(sys.argv[1]); out=Path(sys.argv[2]);out.mkdir(exist_ok=False)
R=5000
countries=['austria','belgium','france','germany','netherlands']
qc=[];boot=[];calib=[];influence=[];cases=[];cases_country=[];forecast=[];daily=[]
def summarize(name,rows):
    pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,float_format='%.12g')
def cj(x):
    low,high=np.nanquantile(x,[.025,.975])
    return {'low':low,'high':high}
def resample(dates,ctry,h):
    # Pair each time resample with the same station draw in both designs.
    rng=np.random.default_rng(20260817)
    wc,wi=np.unique(dates.to_period('W-SUN'),return_inverse=True)
    nw=len(wc)
    groups=[np.flatnonzero(ctry==c) for c in sorted(set(ctry))]
    fixed=np.zeros((R,len(dates)));sites=np.zeros((R,len(ctry)))
    for i in range(R):
        wt=np.bincount(rng.integers(0,nw,size=nw),minlength=nw)
        fixed[i]=wt[wi]
        chosen=np.concatenate([rng.choice(j,size=len(j),replace=True) for j in groups])
        sites[i]=np.bincount(chosen,minlength=len(ctry))
    strata=(dates-pd.Timedelta(hours=h)).to_period('Q')
    mov=np.zeros_like(fixed);rng=np.random.default_rng(20261027)
    for q in sorted(strata.unique()):
        idx=np.flatnonzero(strata==q);n=len(idx)
        start=rng.integers(0,n,size=(R,ceil(n/7)))
        sel=((start[:,:,None]+np.arange(7))%n).reshape(R,-1)[:,:n]
        mov[:,idx]=np.array([np.bincount(x,minlength=n) for x in sel])
    return fixed,mov,sites
for k,h in enumerate([24,48]):
    a=pd.read_parquet(root/'results'/f'step{h}_augmented_scores.parquet')
    a['d']=a.m2_twcrps_mm-a.raw_twcrps_fair_mm
    a['e']=a.m2_twcrps_mm-a.raw_twcrps_empirical_mm
    a['f']=a.m2_crps_mm-a.raw_crps_fair_mm
    a['s']=((a.date.dt.month%12)//3).map({0:'DJF',1:'MAM',2:'JJA',3:'SON'})
    assert len(a)==84111 and not a.duplicated(['date','station']).any()
    assert np.isfinite(a[['d','e','f']].values).all()
    dates=pd.DatetimeIndex(sorted(a.date.unique()));assert len(dates)==730
    tmp=a.pivot(index='date',columns='station',values='d').sort_index().sort_index(axis=1)
    sid=tmp.columns
    ctry=a.drop_duplicates('station').set_index('station').loc[sid,'country'].to_numpy()
    week,mov,sites=resample(dates,ctry,h)
    valid=np.isfinite(tmp.values).astype(float)
    values=np.nan_to_num(tmp.values)
    for name,weights in [('calendar_week',week),('quarter_7d',mov)]:
        num=weights@values;den=weights@valid
        for choice,mult in [('fixed',1),('within_country',sites)]:
            sam=(num*mult).sum(1)/(den*mult).sum(1)
            boot.append(dict(lead=h,time=name,stations=choice,n=R,delta_mm=a.d.mean(),**cj(sam)))
    # Jointly resample bin events, forecast probabilities and denominators.
    for model in ['m2','raw']:
        prob=a[model+'_probability']
        for l,u in [(.4,.6),(.6,.8),(.8,1.)]:
            select=(prob>=l)&((prob<u) if u<1 else (prob<=1))
            b=a[select];d=b.event_q95-prob[select]
            g=d.groupby(b.date).agg(['sum','size']).reindex(dates,fill_value=0)
            den=mov@g['size'].values;num=mov@g['sum'].values
            ci=cj(np.divide(num,den,out=np.full(R,np.nan),where=den>0)) if b.event_q95.sum()>=20 and b.date.nunique()>=20 else {}
            calib.append(dict(lead=h,model=model,lower=l,upper=u,n=len(b),dates=b.date.nunique(),events=int(b.event_q95.sum()),mean_p=prob[select].mean(),freq=b.event_q95.mean(),obs_minus_p=d.mean(),**ci))
    # Exact-zero runs in untouched historical tp6 observations, sorted by valid time.
    t=np.load(root/'evidence/official_reforecast_coordinates.npz')['valid_time'].astype('datetime64[ns]').astype('datetime64[D]')[:,:,k]
    tr=(t>=np.datetime64('1997-01-01'))&(t<np.datetime64('2017-01-01'))
    order=t[tr].argsort();td=t[tr][order]
    assert len(td)==len(np.unique(td))==4074
    flags=[];index=0;forecast_count=np.zeros(len(dates))
    for c in countries:
        with np.load(root/'evidence'/(c+'_steps24_48.npz'),allow_pickle=False) as z:
            hist=z['reforecast_obs_tp_m'][:,:,k,:][tr][order]*1000.
            members=z['forecast_tp_m'][:,:,:,k].astype(float)*1000.
            assert (members>-.1).all()
            for i,obs in enumerate(hist.T):
                ind=index;index+=1
                if ind not in sid:continue
                b=a[a.station==ind]
                assert (b.country==c).all()
                e=np.diff(np.r_[0,(obs==0).astype(int),0])
                st=np.where(e==1)[0];en=np.where(e==-1)[0]
                r=np.argmax(en-st);m=en[r]-st[r]
                q=np.nanquantile(np.maximum(obs,0.),.95,method='median_unbiased')
                assert np.allclose(b.q95_mm,q)
                forecast_count+=(members[i]>q).mean(axis=0)
                if m>=300: flags.append(ind)
                qc.append(dict(lead=h,index=ind,country=c,station_id=int(z['station_id'][i]),name=z['station_name'][i],
                    longest_zero_run=m,start=td[st[r]],end=td[en[r]-1],train_valid=int(np.isfinite(obs).sum()),q95_mm=q,
                    test_n=len(b),test_exceed=int(b.event_q95.sum()),test_rate=b.event_q95.mean(),delta_mm=b.d.mean()))
    assert index==122
    # This label uses all 116 forecast sites, including sites missing a verifying observation on this day.
    for cut in [3,5,7]:
        mask=forecast_count>=cut
        dsum=values.sum(1);nsum=valid.sum(1)
        def contrast(w):
            return (w@(dsum*mask))/(w@(nsum*mask))-(w@(dsum*~mask))/(w@(nsum*~mask))
        forecast.append(dict(lead=h,cut=cut,days=mask.sum(),high_n=nsum[mask].sum(),high_d=dsum[mask].sum()/nsum[mask].sum(),
           other_d=dsum[~mask].sum()/nsum[~mask].sum(),diff=contrast(np.ones(len(dates))),**cj(contrast(mov))))
    # Delete one group from the all-case mean. No relabelling or refits.
    cnt=a.groupby('date').event_q95.sum();hot=cnt>=5
    ep=(hot & ~hot.shift(fill_value=False)).cumsum().where(hot)
    np.testing.assert_allclose(a.episode,a.date.map(ep),equal_nan=True)
    assert ep.max()==116
    for key in ['date','episode','station','country','s']:
        g=a.groupby(key,observed=True).agg(n=('d','size'),total=('d','sum'),start=('date','min'),end=('date','max'),emp=('e','sum'),crps=('f','sum'))
        for label,b in g.iterrows():
            d_drop=(a.d.sum()-b.total)/(len(a)-b.n)
            influence.append(dict(lead=h,unit=key,name=label,start=b.start,end=b.end,removed=b.n,retained=len(a)-b.n,
                original=a.d.mean(),within=b.total/b.n,after=d_drop,flip=(d_drop*a.d.mean()<0),after_empirical=(a.e.sum()-b.emp)/(len(a)-b.n),after_crps=(a.f.sum()-b.crps)/(len(a)-b.n)))
    for th in [150,300,500,1000,2000]:
        drop=[i['index'] for i in qc if i['lead']==h and i['longest_zero_run']>=th]
        b=a[~a.station.isin(drop)]
        cases.append(dict(lead=h,rule='drop_zero_run_ge_'+str(th),n=len(b),stations=b.station.nunique(),delta=b.d.mean(),empirical=b.e.mean(),crps=b.f.mean()))
    for label,mask in [('all',np.ones(len(a),bool)),('2018-08-10',a.date=='2018-08-10'),('2018-08-10_11',a.date.between('2018-08-10','2018-08-11'))]:
        b=a[mask]; cases.append(dict(lead=h,rule=label,n=len(b),stations=b.station.nunique(),delta=b.d.mean(),empirical=b.e.mean(),crps=b.f.mean()))
        for country,c in b.groupby('country'):
            cases_country.append(dict(lead=h,scope=label,country=country,n=len(c),exceed=int(c.event_q95.sum()),rain_max=c.obs_mm.max(),mean_raw_p=c.raw_probability.mean(),mean_m2_p=c.m2_probability.mean(),total_d=c.d.sum(),mean_d=c.d.mean()))
    g=pd.read_csv(root/'results'/f'step{h}_member_daily_components.csv',parse_dates=['date'])
    for design,b in g.groupby('design'):
        b=b.sort_values('date')
        np.testing.assert_allclose(b.valid_n,valid.sum(1))
        np.testing.assert_allclose(b.m2_full-b.raw_adjusted_full,values.sum(1),atol=1e-9)
        for metric in ['m2_shift','difference_adjusted_reduced','difference_empirical_reduced','difference_adjusted_shift','difference_empirical_shift']:
            z=b[metric].to_numpy();n=b.valid_n.to_numpy()
            leave=(z.sum()-z)/(n.sum()-n)
            avg=z.sum()/n.sum()
            daily.append(dict(lead=h,design=design,metric=metric,all_days=avg,drop_date_min=leave.min(),drop_date_max=leave.max(),flips=int((avg*leave<0).sum()),drop_20180810=leave[dates.get_loc('2018-08-10')],**cj((mov@z)/(mov@n))))
for name,rows in [('zero_runs',qc),('bootstrap',boot),('calibration',calib),('leave_one_out',influence),('sensitivity',cases),('event_country',cases_country),('forecast_days',forecast),('member_daily_stability',daily)]:summarize(name,rows)
