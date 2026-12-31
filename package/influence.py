"""Delete each valid date or observed multi-station episode in turn for the
archived fit, thresholds and 100 unrestricted subsets. Place alongside
m2_replay.py and run python influence.py PROJECT_ROOT NEW_OUTPUT.csv
"""
import json,sys
from pathlib import Path
import pandas as pd
import numpy as np
from m2_replay import load_cases,evaluate
p=Path(sys.argv[1]);rows=[]
for h in [24,48]:
    x,y,u,doy,cc,day=load_cases(p,h,with_index=True)
    par=np.asarray(json.loads((p/f'inputs/outputs/models/step{h}_m2_summary.json').read_text())['final_fit']['params'])
    phase=2*np.pi*doy/365.25
    intercept=par[cc]+par[5]*np.sin(phase)+par[6]*np.cos(phase)
    asked=json.loads((p/f'results/step{h}_original_unrestricted_subsets.json').read_text())
    ar=pd.read_csv(p/'results/member_subset_scores.csv')
    ref=ar[(ar.lead==h)&(ar.design=='original_unrestricted')].sort_values('replicate')
    active=np.bincount(day,weights=(y>u),minlength=730)>=5
    episode=np.cumsum(active & ~np.r_[False,active[:-1]])*active
    dates=np.datetime64('2017-01-01')+np.arange(730)+h//24
    d=np.empty((101,730))
    n=np.bincount(day,minlength=730)
    for r,ix in enumerate([list(range(51))]+asked):
        a=x[:,ix]
        m2=evaluate(a,y,u,np.maximum(1,u),intercept,par,tail_only=True)
        z=np.maximum(a,u[:,None]);m=len(ix)
        raw=np.abs(z-np.maximum(y,u)[:,None]).mean(1)-(np.sort(z,axis=1)*(2*np.arange(m)-m+1)).sum(1)/(m*(m-1))
        d[r]=np.bincount(day,weights=m2-raw,minlength=730)
    np.testing.assert_allclose(d[1:].sum(1)/len(y),ref.difference_adjusted,atol=1e-9,rtol=0)
    assert np.isclose(d[0].sum()/len(y),[-0.00265591780766,-0.00061240947183][h//24-1],rtol=0,atol=1e-9)
    def add(label,mask):
        vals=d[:,~mask].sum(1)/n[~mask].sum()
        rows.append(dict(lead=h,removed=label,start=dates[mask][0] if mask.any() else '',end=dates[mask][-1] if mask.any() else '',
                         retained=n[~mask].sum(),full_delta=vals[0],mean_subset_delta=vals[1:].mean(),mean_shift=np.mean(vals[1:]-vals[0]),
                         subset_positive=int(np.sum(vals[1:]>0)),opposite_to_full=int(np.sum(vals[1:]*vals[0]<0)),subsets=len(asked)))
    add('none',np.zeros(730,dtype=bool)); print(rows[-1],flush=True)
    for dt in dates:add('day',dates==dt)
    for ep in range(1,episode.max()+1):add('episode',episode==ep)
with open(sys.argv[2],'x') as f:pd.DataFrame(rows).to_csv(f,index=False,float_format='%.12g')
