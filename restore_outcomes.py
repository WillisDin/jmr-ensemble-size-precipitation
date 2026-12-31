"""Rejoin public station observations to the archived score panels after rebuilding evidence/."""
from pathlib import Path
import numpy as np,pandas as pd
p=Path('package/inputs_local')
for k,h in enumerate((24,48)):
    path=p/f'results/step{h}_augmented_scores.parquet'
    if path.exists():raise SystemExit('An augmented panel already exists. Keep that version or work from a new copy.')
    a=pd.read_parquet(p/f'results/step{h}_scores.parquet')
    obs=[]
    for name in ('austria','belgium','france','germany','netherlands'):
        with np.load(p/f'evidence/{name}_steps24_48.npz') as z:
            obs.append(z['forecast_obs_tp_m'][:,k,:].astype(float)*1000)
    x=np.maximum(np.column_stack(obs),0)
    day=(a.date-pd.Timestamp('2017-01-01')).dt.days.to_numpy()-h//24
    assert day.min()==0 and day.max()==729 and x.shape==(730,122)
    a['obs_mm']=x[day,a.station.to_numpy()]
    assert np.isfinite(a.obs_mm).all() and ((a.obs_mm>a.q95_mm)==a.event_q95).all()
    a.to_parquet(path,index=False)
    print(path,len(a))
