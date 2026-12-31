"""Recompute pointwise weather intervals for Figure 1c,d."""
from pathlib import Path
import pandas as pd
import numpy as np
import sys
folder=Path(__file__).resolve().parent
base=folder.parent
if len(sys.argv)==3:base=Path(sys.argv[2])
sys.path.insert(0,str(base/'rank'))
from rank_weather import weather_weights
C=pd.read_csv(base/'mechanism'/'size.csv')
w=weather_weights(pd.date_range('2017-01-01',periods=730))
rows=[]
for (h,m,k),a in pd.read_csv(folder/'daily.csv').groupby(['lead','n','metric']):
    assert list(a.day)==list(range(730)) and a.cases.sum()==84111
    v=a.total.sum()/a.cases.sum()
    q=C[(C.lead==h)&(C.metric==k)]
    t=q.full.iloc[0] if m==51 else q[q.n==m]['mean'].item()
    assert abs(v-t)<1.e-12
    lo,hi=np.quantile((w@a.total.to_numpy())/(w@a.cases.to_numpy()),[.025,.975])
    rows.append([h,m,k,v,lo,hi])
df=pd.DataFrame(rows,columns=['lead','n','metric','D','lo','hi'])
assert len(df)==24
if '--save' in sys.argv:df.to_csv(folder/'intervals.csv',index=False,float_format='%.15g',mode='x')
else:
    pd.testing.assert_frame_equal(df,pd.read_csv(folder/'intervals.csv'),rtol=0,atol=2e-13)
    print('Verified 24 pointwise differences and weather intervals in Figure 1c,d.')
