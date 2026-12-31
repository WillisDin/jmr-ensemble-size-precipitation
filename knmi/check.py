"""Check station selection, coverage and optional author-side observations."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def verify(root=Path('.'),here=Path(__file__).resolve().parent):
    here=Path(here)
    root=Path(root)
    src=here/'results'
    sites=pd.read_csv(src/'sites.csv',converters={'q24_mm':float,'q48_mm':float})
    cov=pd.read_csv(src/'coverage.csv').set_index(['initialization_year','lead'])
    add=pd.read_csv(src/'candidates.csv')
    ref=pd.read_csv(root/'external/reference/sites.csv').set_index('id')
    fit=pd.read_csv(root/'models/thresholds.csv').query("country=='netherlands' and rule=='original' and used")
    assert len(sites)==sites.station_id.nunique()==28 and set(sites.station_id)==set(fit.station_id)
    np.testing.assert_allclose(sites[['lat','lon']],ref.loc[sites.station_id,['lat','lon']],atol=1e-10,rtol=0)
    for h in (24,48):
        q=fit[fit.lead==h].set_index('station_id').loc[sites.station_id,'q95_mm'].to_numpy()
        np.testing.assert_array_equal(sites[f'q{h}_mm'],q)
        for year in range(2019,2023):
            n=366 if year==2020 else 365
            r=cov.loc[(year,h)]
            assert r.stations==28 and r.days==n and r.valid+r.missing==28*n
            assert 0<=r.above_epsilon<=r.above<=r.valid
    assert len(add)==21 and not set(add.station_id)&set(ref.index)
    candidates=add.loc[add[['n24','n48']].min(axis=1)>=.9*1461]
    assert len(candidates)==4 and (candidates.historical_n<.90*7305).all()
    np.testing.assert_allclose(candidates.historical_n/7305,candidates.historical_fraction,atol=1e-12)
    original=pd.read_csv(root/'external/reference/qc.csv').query("archive=='WB2021' and fit=='frozen' and mode=='plan'").set_index('lead')
    for h in (24,48):
        old=original.loc[h]
        r=cov.loc[(2021,h)]
        assert r.valid==old.eligible and r.above==old.exceed
        assert abs(r.mean_mm-old.mean_obs)<1e-12
    obs=here/'private/observations.csv.gz'
    if obs.is_file():
        a=pd.read_csv(obs,parse_dates=['date'],converters={'y_mm':lambda x:float(x) if x else np.nan})
        assert len(a)==1462*28
        y=a.pivot(index='date',columns='station_id',values='y_mm').loc[:,sites.station_id]
        assert y.index.equals(pd.date_range('2019-01-02','2023-01-02'))
        for (yr,h),r in cov.iterrows():
            idx=pd.date_range(f'{yr}-01-01',f'{yr}-12-31')+pd.Timedelta(hours=h)
            arr=y.loc[idx].to_numpy()
            assert np.isfinite(arr).sum()==r.valid and abs(np.nanmean(arr)-r.mean_mm)<1e-12
            q=sites[f'q{h}_mm'].to_numpy()
            assert (arr>q).sum()==r.above and (arr-q>1.e-9).sum()==r.above_epsilon
            x=root/'external/stations.npz'
            if yr==2021 and x.exists():
                with np.load(x) as f:
                    j=[list(f['station_id']).index(k) for k in sites.station_id]
                    np.testing.assert_array_equal(arr,f['y_mm'][:,j,h//24-1])
    print('Verified Dutch station eligibility, coordinates, thresholds and 2019–2022 coverage.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path,nargs='?',default=Path('.'))
    p.add_argument('--results-root',type=Path,default=Path(__file__).resolve().parent)
    a=p.parse_args()
    verify(a.archive,a.results_root)
