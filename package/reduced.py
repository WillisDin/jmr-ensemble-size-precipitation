"""99-site sensitivity. Run python reduced.py PROJECT_ROOT DIRECTORY_WITH_REFIT_AND_ZERO_RUNS
Uses the same 100 unrestricted member draws. Recompute scores with refitted parameters.
Keep the original verification dates for the two-day influence example. Intervals
condition on fitted coefficients. Week and station bootstrap mirrors the paper.
"""
from pathlib import Path
import sys,json
import pandas as pd
import numpy as np
from m2_replay import load_cases,evaluate
p=Path(sys.argv[1]);out=Path(sys.argv[2]); rows=[]
qc=pd.read_csv(out/'zero_runs.csv')
for h in [24,48]:
    x,y,u,doy,cc,day=load_cases(p,h,with_index=True)
    ids=pd.read_parquet(p/f'results/step{h}_augmented_scores.parquet',columns=['station','date','obs_mm','country','q95_mm'])
    ids=ids.sort_values(['country','date','station'])
    np.testing.assert_allclose(y,ids.obs_mm)
    np.testing.assert_allclose(u,ids.q95_mm)
    days=np.datetime64('2017-01-01')+np.arange(730)+h//24
    np.testing.assert_array_equal(days[day],ids.date.to_numpy().astype('datetime64[D]'))
    keep=ids.station.isin(qc[(qc.lead==h)&(qc.longest_zero_run<300)]['index']).to_numpy()
    x,y,u,doy,cc,day=[t[keep] for t in [x,y,u,doy,cc,day]]
    station,st=np.unique(ids.station.values[keep],return_inverse=True)
    assert len(y)==71701 and len(station)==99
    rr=pd.read_csv(out/'refit.csv').set_index('lead_h').loc[h]
    par=np.array([rr['param_'+str(j)] for j in range(13)])
    phase=2*np.pi*doy/365.25
    intercept=par[cc]+par[5]*np.sin(phase)+par[6]*np.cos(phase)
    asked=json.loads((p/f'results/step{h}_original_unrestricted_subsets.json').read_text())
    sel=~((days[day]>=np.datetime64('2018-08-10'))&(days[day]<=np.datetime64('2018-08-11')))
    d=np.empty((101,2))
    for r,ix in enumerate([list(range(51))]+asked):
        a=x[:,ix];m=len(ix)
        m2=evaluate(a,y,u,np.maximum(1,u),intercept,par,tail_only=True)
        z=np.maximum(a,u[:,None])
        raw=np.abs(z-np.maximum(y,u)[:,None]).mean(1)-(np.sort(z,axis=1)*(2*np.arange(m)-m+1)).sum(1)/(m*(m-1))
        dif=m2-raw
        d[r]=[dif.mean(),dif[sel].mean()]
        if r==0:
            assert abs(d[0,0]-rr.twcrps_delta_adj_mm)<1e-8
            base=dif.copy()
            first=np.zeros((730,99));first[day,st]=base
            mask=np.zeros_like(first);mask[day,st]=1
            wc,wi=np.unique(pd.DatetimeIndex(days).to_period('W-SUN'),return_inverse=True)
            rng=np.random.default_rng(20260817)
            wt=np.zeros((5000,730));ws=np.zeros((5000,99))
            groups=[np.unique(st[cc==c]) for c in range(5)]
            for k in range(5000):
                wt[k]=np.bincount(rng.integers(0,len(wc),size=len(wc)),minlength=len(wc))[wi]
                ws[k]=np.bincount(np.concatenate([rng.choice(j,len(j),replace=True) for j in groups]),minlength=99)
            ci=np.quantile(((wt@first)*ws).sum(1)/((wt@mask)*ws).sum(1),[.025,.975])
    for j in range(2):
        rows.append(dict(lead=h,scope=['all','drop_20180810_11'][j],n=[len(y),sel.sum()][j],full_delta=d[0,j],low=ci[0] if j==0 else None,high=ci[1] if j==0 else None,
                          subset_mean=d[1:,j].mean(),mean_shift=d[1:,j].mean()-d[0,j],reversals=int((d[1:,j]*d[0,j]<0).sum()),draws=len(asked)))
print(pd.DataFrame(rows).to_string(index=False))
with (out/'reduced.csv').open('x') as f:pd.DataFrame(rows).to_csv(f,index=False,float_format='%.12g')
