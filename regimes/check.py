"""Recalculate the archived contrasts and intervals without raw input arrays."""
from pathlib import Path
import pandas as pd
import numpy as np

def verify(root=Path('.'),here=Path(__file__).resolve().parent):
    root=Path(root)
    supplied=pd.read_csv(here/'results/groups.csv')
    audit=pd.read_csv(here/'results/counts.csv')
    labels=pd.read_csv(here/'results/daily_flags.csv')
    assert len(supplied)==len(audit)==6 and len(labels)==1460
    for h in (24,48):
        ref=pd.read_csv(root/f'package/inputs_local/results/step{h}_member_daily_components.csv').query("design=='original_unrestricted'").sort_values('date')
        flags=labels[labels.lead==h]
        assert len(ref)==len(flags)==730
        assert np.array_equal(flags.valid_utc,ref.date) and np.array_equal(flags.valid_cases,ref.valid_n)
        n=ref.valid_n.to_numpy()
        dl=ref.m2_shift.to_numpy()
        er=(ref.raw_empirical_full-ref.raw_adjusted_full).to_numpy()*(51/11-1)
        full=ref.m2_full.to_numpy()
        dates=(pd.to_datetime(flags.valid_utc)-pd.Timedelta(hours=h)).dt.to_period('Q').to_numpy()
        rng=np.random.default_rng(20261027)
        ix=[]
        for q in sorted(set(dates)):
            pos=np.flatnonzero(dates==q);k=len(pos)
            start=rng.integers(0,k,size=(5000,-(-k//7),1))
            ix.append(pos[((start+np.arange(7))%k).reshape(5000,-1)[:,:k]])
        ids=np.concatenate(ix,axis=1)
        matrix=np.column_stack([n,dl,er,full])
        def check(a,code,series):
            x=np.quantile(series[1:],[.025,.975])
            np.testing.assert_allclose(np.r_[series[0],x],[a[code],a[code+'_lo'],a[code+'_hi']],rtol=0,atol=(2e-9 if 'change' in code or 'expected_emp' in code else 2e-6))
        for rule,key,limit in [('observed_ge5','observed_count',5),('forecast_valid_ge5','valid_votes',255),('forecast_all_ge5','all_votes',255)]:
            z=audit[(audit.lead==h)&(audit.rule==rule)].iloc[0]
            keep=flags[key].to_numpy()>=limit
            assert keep.sum()==z.days and n[keep].sum()==z.station_dates
            assert (np.diff(np.r_[0,keep,0].astype(int))==1).sum()==z.runs
        for cut in [3,5,7]:
            a=supplied[(supplied.lead==h)&(supplied.cut==cut)].iloc[0]
            m=flags.all_votes.to_numpy()>=51*cut
            groups={}
            total=np.r_[dl.sum(),dl[ids].sum(1)]
            for label,keep in [('high',m),('low',~m)]:
                v=matrix*keep[:,None]
                counts,inc,den,loss=np.vstack([v.sum(0),v[ids].sum(1)]).T
                groups[label]=[inc/counts,inc/den,inc/loss]
                assert a[label+'_days']==keep.sum() and a[label+'_n']==counts[0]
                for k,data in zip(['change','ratio','loss_fraction','expected_emp','net_share'],groups[label]+[den/counts,inc/total]):
                    check(a,label+'_'+k,data)
            for k,high,low in zip(['change','ratio','fraction'],groups['high'],groups['low']):
                check(a,k+'_contrast',high-low)
    print('Verified all three date definitions and six paired forecast-stratified contrasts.')
if __name__=='__main__':
    verify()
