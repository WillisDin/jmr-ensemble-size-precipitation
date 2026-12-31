"""Offline, descriptive two-window verification at Dutch stations.
Usage: python dutch_two_windows.py DATA_DIR RESULTS_DIR [--corrected corrected.parquet]
The optional table contains date (verification midnight UTC), station_id, obs_prev_mm, obs_target_mm.
It changes window assignment only. Score columns remain those supplied in the input.
"""
from pathlib import Path
import argparse
import numpy as np,pandas as pd
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('data',type=Path);parser.add_argument('out',type=Path)
parser.add_argument('--corrected',type=Path)
args=parser.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
cases=['2017-01-13','2018-08-10']
t=pd.read_parquet(args.data/'dutch_two_windows.parquet')
t['date']=pd.to_datetime(t.date)
assert not t.duplicated(['lead','date','station_id']).any()
if args.corrected:
    q=pd.read_parquet(args.corrected)
    q['date']=pd.to_datetime(q.date)
    t=t.merge(q[['station_id','date','obs_prev_mm','obs_target_mm']],on=['station_id','date'],how='left',validate='many_to_one')
else:
    t['obs_prev_mm']=t.obs_prev_raw_mm.clip(lower=0)
    t['obs_target_mm']=t.obs_target_raw_mm.clip(lower=0)
t['d']=t.m2_twcrps_mm-t.raw_twcrps_fair_mm
t['demp']=t.m2_twcrps_mm-t.raw_twcrps_empirical_mm
t['dbrier']=(t.m2_probability-t.event_q95)**2-(t.raw_probability-t.event_q95)**2
t['dp']=t.m2_probability-t.raw_probability
t=t.dropna(subset=['obs_prev_mm','obs_target_mm','forecast_prev_mm','forecast_target_mm','d','demp'])
shared=t[t.duplicated(['date','station_id'],keep=False)]
def daily(sub):
    s=sub.groupby(['lead','date']).agg(n=('station_id','size'),obs_prev=('obs_prev_mm','mean'),obs_target=('obs_target_mm','mean'),
        ens_prev=('forecast_prev_mm','mean'),ens_target=('forecast_target_mm','mean'),delta_mm=('d','mean'),delta_emp_mm=('demp','mean'),
        delta_bs=('dbrier','mean'),delta_p=('dp','mean'),n_event=('event_q95','sum'),raw_expected=('raw_probability','sum'),m2_expected=('m2_probability','sum')).reset_index()
    s['obs_total']=s.obs_prev+s.obs_target;s['ens_total']=s.ens_prev+s.ens_target
    def code(a,b):return np.select([(a-b)>1e-8,(b-a)>1e-8],['early','target'],default='tie')
    s['obs_wetter']=code(s.obs_prev,s.obs_target)
    s['ens_wetter']=code(s.ens_prev,s.ens_target)
    s['group']=s.obs_wetter+'_'+s.ens_wetter
    return s
def stats(v):
    d=v.delta_mm;n=v.n
    return dict(days=len(v),station_days=n.sum(),min_n=n.min(),max_n=n.max(),day_mean_mm=d.mean(),day_median_mm=d.median(),
       pair_mean_mm=(n*d).sum()/n.sum(),relative_to_empirical_mm=(n*v.delta_emp_mm).sum()/n.sum(),
       pair_mean_delta_bs=(n*v.delta_bs).sum()/n.sum(),days_better=(d<0).sum(),days_worse=(d>0).sum(),
       obs_total_mean=v.obs_total.mean(),forecast_total_mean=v.ens_total.mean(),obs_target_mean=v.obs_target.mean(),
       forecast_target_mean=v.ens_target.mean(),event_total=v.n_event.sum(),raw_expected=v.raw_expected.sum(),m2_expected=v.m2_expected.sum(),
       loo_day_min=((d.sum()-d)/(len(d)-1)).min() if len(d)>1 else np.nan,
       loo_day_max=((d.sum()-d)/(len(d)-1)).max() if len(d)>1 else np.nan)
tables=[];cnt=[];pairs=[]
for panel,sub in [('per_lead',t),('common',shared)]:
    day=daily(sub)
    day.to_csv(out/f'dutch_dates_{panel}.csv',index=False,float_format='%.12g')
    for cutoff in [3,1,5]:
        ok=(day.obs_total>=cutoff-1e-8)&(day.ens_total>=cutoff-1e-8)
        for h,g in day.groupby('lead'):
            sel=g[ok.loc[g.index]]
            cnt.append(dict(panel=panel,lead=h,cutoff=cutoff,days=len(g),min_n=g.n.min(),max_n=g.n.max(),selected=len(sel),
                excluded=len(g)-len(sel),ties=((sel.obs_wetter=='tie')|(sel.ens_wetter=='tie')).sum()))
            for omit in [False,True]:
                subset=sel[~sel.date.isin(pd.to_datetime(cases))] if omit else sel
                for group,v in subset.groupby('group'):
                    tables.append(dict(panel=panel,lead=h,cutoff=cutoff,drop_cases=omit,group=group,**stats(v)))
    if panel=='common':
        a=day[day.lead==48].merge(day[day.lead==24],on='date',suffixes=('_48','_24'),validate='one_to_one')
        np.testing.assert_allclose(a.obs_total_48,a.obs_total_24)
        np.testing.assert_array_equal(a.n_48,a.n_24)
        # Anchor event selection at 48 h, then compare to the later issue on identical dates and sites.
        a=a[(a.obs_total_48>=3-1e-8)&(a.ens_total_48>=3-1e-8)]
        for g,b in a.groupby('group_48'):
            pairs.append(dict(group_48=g,n=len(b),target_selected_at24=(b.ens_target_24>b.ens_prev_24).sum(),
                aligned_at24=(b.ens_wetter_24==b.obs_wetter_24).sum(),below_3mm_at24=(b.ens_total_24<3-1e-8).sum(),
                d48_day_mean=b.delta_mm_48.mean(),d24_day_mean=b.delta_mm_24.mean(),
                d48_pair_mean=np.average(b.delta_mm_48,weights=b.n_48),d24_pair_mean=np.average(b.delta_mm_24,weights=b.n_24)))
pd.DataFrame(tables).to_csv(out/'dutch_groups.csv',index=False,float_format='%.12g')
pd.DataFrame(cnt).to_csv(out/'dutch_denominators.csv',index=False)
pd.DataFrame(pairs).to_csv(out/'dutch_paired_leads.csv',index=False,float_format='%.12g')
