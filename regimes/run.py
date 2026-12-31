"""Replay weather stratification in a restored archive. See README.md."""
from pathlib import Path
import sys,os,json
for label in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[label]='1'
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd

def daily(root,h):
    from m2_replay import load_cases,evaluate,COUNTRIES
    src=root/'package/inputs_local'
    x,y,u,doy,cc,day=load_cases(src,h,with_index=True)
    dates=pd.date_range('2017-01-01',periods=730)+pd.Timedelta(hours=h)
    n=np.bincount(day)
    observed=np.bincount(day,weights=(y>u)).astype(int)
    valid_votes=np.bincount(day,weights=(x>u[:,None]).sum(1)).astype(int)
    all_votes=np.zeros(730,dtype=int)
    old_float=np.zeros(730)
    full_thresholds=pd.read_csv(root/'models/thresholds.csv',dtype={'q95_mm':str}).query("lead==@h and rule=='original'").sort_values('index')
    assert full_thresholds.q95_mm.notna().sum()==116
    for name in COUNTRIES:
        rows=full_thresholds[full_thresholds.country==name]
        with np.load(src/'evidence'/f'{name}_steps24_48.npz') as f:
            np.testing.assert_array_equal(f['station_id'],rows.station_id)
            q=rows.q95_mm.astype(float).to_numpy()
            xx=f['forecast_tp_m'][:,:,:,h//24-1].astype(float)*1000
            assert np.isfinite(xx).all() and np.min(xx)>-0.1
            votes=np.sum(xx>q[:,None,None],axis=1)
            for v in votes[np.isfinite(q)]:
                all_votes+=v
                old_float+=v/51
    assert np.all(valid_votes<=all_votes)
    data=pd.read_parquet(src/f'results/step{h}_augmented_scores.parquet')
    grouped=data.groupby('date')
    np.testing.assert_array_equal(grouped.size().index,dates)
    np.testing.assert_array_equal(n,grouped.size())
    np.testing.assert_array_equal(valid_votes,np.rint(grouped.raw_probability.sum()*51))
    np.testing.assert_array_equal(observed,grouped.event_q95.sum())
    selected=observed>=5
    ep=pd.read_csv(root/'package/tables/unrestricted.csv').query("lead==@h and removed=='episode'")
    flag=np.diff(np.r_[0,selected,0].astype(int))
    begins=dates[flag[:-1]==1];ends=dates[flag[1:]==-1]
    assert len(begins)==len(ep)==len(ends)==116
    np.testing.assert_array_equal(begins.strftime('%Y-%m-%d'),ep.start)
    np.testing.assert_array_equal(ends.strftime('%Y-%m-%d'),ep.end)
    assert n[selected].sum()==(84111-ep.retained).sum()
    assert np.array_equal(old_float>=5,all_votes>=255)
    assert np.array_equal(old_float>=7,all_votes>=357)
    # Ties in floating-point probability sums do not define membership here.
    assert np.all(np.abs(old_float[all_votes==153]-3)<1e-12)
    assert not np.any((old_float>=3)[all_votes==153])
    assert np.array_equal((old_float>=3)!=(all_votes>=153),all_votes==153)
    assert np.sum(all_votes==153)==(h==48)
    params=np.asarray(json.loads((src/f'inputs/outputs/models/step{h}_m2_summary.json').read_text())['final_fit']['params'])
    phase=doy*(2*np.pi/365.25)
    intercept=params[cc]+params[5]*np.sin(phase)+params[6]*np.cos(phase)
    draws=json.loads((src/f'results/step{h}_original_unrestricted_subsets.json').read_text())
    assert len(draws)==100 and all(len(set(d))==len(d)==11 for d in draws)
    score=lambda a:evaluate(a,y,u,np.maximum(1,u),intercept,params,True)
    full=score(x)
    reduced=np.zeros_like(full)
    for ids in draws:
        reduced+=score(x[:,ids])/len(draws)
    counts=np.arange(1,51)
    excess=np.sort(np.maximum(x-u[:,None],0),axis=1)
    scale=np.diff(excess,axis=1)@(counts*(51-counts))/(51*50)
    denominator=scale*(1/11-1/51)
    raw=np.mean(abs(excess-np.maximum(y-u,0)[:,None]),axis=1)-scale
    def total(z):
        return np.bincount(day,weights=z)
    dl=total(reduced-full);er=total(denominator)
    ref=pd.read_csv(src/f'results/step{h}_member_daily_components.csv').query("design=='original_unrestricted'").sort_values('date')
    np.testing.assert_array_equal(ref.date,dates.strftime('%Y-%m-%d'))
    np.testing.assert_allclose(dl/n,ref.m2_shift/n,rtol=0,atol=1e-7)
    np.testing.assert_allclose(er/n,(ref.raw_empirical_full-ref.raw_adjusted_full)*(51/11-1)/n,rtol=0,atol=1e-7)
    a=pd.read_csv(root/'extra/ratios.csv').query("archive=='EUPP1718' and lead==@h and m==11").iloc[0]
    np.testing.assert_allclose([dl.sum()/n.sum(),er.sum()/n.sum(),dl.sum()/er.sum()],[a.csg_change,a.expected_emp_change,a.ratio],atol=1e-10,rtol=0)
    z=pd.read_csv(root/'mechanism/decompose.csv').query("lead==@h and stratum=='active'").iloc[0]
    mask=valid_votes>=255
    assert n[mask].sum()==z.n and abs(dl[mask].sum()/z.n-z.CSG)<1e-10
    refdays=pd.read_csv(root/'package/tables/forecast_days.csv').query('lead==@h')
    for t in refdays.itertuples():
        mask=old_float>=t.cut
        assert mask.sum()==t.days and n[mask].sum()==t.high_n
        assert abs((full-raw)[mask[day]].mean()-t.high_d)<1e-8
    labels=pd.DataFrame(dict(lead=h,valid_utc=dates.strftime('%Y-%m-%d'),valid_cases=n,observed_count=observed,valid_votes=valid_votes,all_votes=all_votes,legacy_ge3=(old_float>=3).astype(int)))
    return labels,np.column_stack((n,dl,er,total(full)))

def analyze(root,h):
    from rank_weather import weather_weights
    labels,values=daily(root,h)
    w=weather_weights(pd.date_range('2017-01-01',periods=730))
    rows=[];checks=[]
    for key,mask in [('observed_ge5',labels.observed_count>=5),('forecast_valid_ge5',labels.valid_votes>=255),('forecast_all_ge5',labels.all_votes>=255)]:
        checks.append(dict(lead=h,rule=key,days=mask.sum(),station_dates=labels.valid_cases[mask].sum(),runs=np.sum(np.diff(np.r_[0,mask,0].astype(int))==1)))
    for cut in (3,5,7):
        high=(labels.all_votes>=51*cut).to_numpy()
        boot=[];ratios=[];relative=[]
        row=dict(lead=h,cut=cut)
        def store(name,point,replicates):
            lo,hi=np.quantile(replicates,[.025,.975])
            row.update({name:point,name+'_lo':lo,name+'_hi':hi})
        for name,mask in [('high',high),('low',~high)]:
            n,dl,er,f=values[mask].sum(0)
            n_b,dl_b,er_b,f_b=(w[:,mask]@values[mask]).T
            assert np.all(n_b>0) and np.all(er_b>0)
            row[name+'_days']=mask.sum();row[name+'_n']=int(n)
            store(name+'_change',dl/n,dl_b/n_b)
            store(name+'_expected_emp',er/n,er_b/n_b)
            store(name+'_ratio',dl/er,dl_b/er_b)
            store(name+'_loss_fraction',dl/f,dl_b/f_b)
            store(name+'_net_share',dl/values[:,1].sum(),dl_b/(w@values[:,1]))
            boot.append(dl_b/n_b)
            ratios.append(dl_b/er_b)
            relative.append(dl_b/f_b)
        store('change_contrast',row['high_change']-row['low_change'],boot[0]-boot[1])
        store('ratio_contrast',row['high_ratio']-row['low_ratio'],ratios[0]-ratios[1])
        store('fraction_contrast',row['high_loss_fraction']-row['low_loss_fraction'],relative[0]-relative[1])
        rows.append(row)
        print(h,cut,{k:round(float(v),9) for k,v in row.items() if k in ('high_n','high_change','low_change','change_contrast','change_contrast_lo','change_contrast_hi','high_net_share','high_ratio','low_ratio')},flush=True)
    return pd.DataFrame(rows),pd.DataFrame(checks),labels

if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    dst=Path(sys.argv[2])
    assert not dst.exists(),'Provide a new results directory'
    sys.path[:0]=[str(root/'package'),str(root/'rank')]
    panels=[analyze(root,h) for h in (24,48)]
    dst.mkdir(parents=True)
    for k,name in enumerate(['groups','counts','daily_flags']):
        pd.concat([p[k] for p in panels],ignore_index=True).to_csv(dst/(name+'.csv'),index=False,float_format='%.12g')
