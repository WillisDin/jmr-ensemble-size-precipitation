"""Compare same-identifier observations ending 00 UTC with the six KNMI hourly reports.
On complete matched windows where the signed total reproduces the EUPPBench source, 
replace the signed total by hourly traces set to zero before summation. No imputation."""
import numpy as np, pandas as pd
from pathlib import Path
from ingest import ev,st,d,month
def process():
    by=[]
    for yr in range(1997,2019):
        for m in range(1,13):
            a=month(yr,m)
            df=pd.read_csv(a,comment='#',header=None,skipinitialspace=True,names=['st','dt','hh','prec'])
            assert set(df.st)<=set(st) and df.prec.min()>=-1 and df.hh.between(1,24).all()
            by.append(df[(df.hh>=19)&(df.dt//100==yr*100+m)])
            if yr==2018 and m==12:by.append(df[(df.hh>=19)&(df.dt==20190101)])
    hr=pd.concat(by,ignore_index=True)
    hr.to_csv('evenings.csv.gz',index=False)
def check():
    hr=pd.read_csv('evenings.csv.gz')
    assert not hr.duplicated(['st','dt','hh']).any()
    obs=hr.pivot(index=['dt','st'],columns='hh',values='prec')
    assert list(obs.columns)==list(range(19,25))
    df=pd.DataFrame(dict(signed=obs.sum(1,min_count=6)*.1,zero=obs.clip(lower=0).sum(1,min_count=6)*.1,ntrace=(obs<0).sum(1))).reset_index()
    df['day']=pd.to_datetime(df.dt.astype(str),format='%Y%m%d')+pd.Timedelta('1D')
    out=[];summary=[]
    for k,h in enumerate([24,48]):
        t=np.load(ev/'official_reforecast_coordinates.npz')['valid_time'][:,:,k]
        for role in ['train','verification']:
            if role=='train':
                train=(t>=np.datetime64('1997'))&(t<np.datetime64('2017'))
                obs=d['reforecast_obs_tp_m'][:,:,k,:][train]*1000
                when=t[train]
            else:
                obs=d['forecast_obs_tp_m'][:,k,:]*1000
                when=d['forecast_time_ns'].astype('datetime64[ns]')+np.timedelta64(h,'h')
            i,j=np.where(np.isfinite(obs))
            src=pd.DataFrame(dict(day=when[i],st=st[j],arch=obs[i,j]))
            v=src.merge(df,on=['day','st'],how='left',validate='many_to_one')
            ok=v.signed.notna()
            matched=ok&((v.arch-v.signed).abs()<1e-5)
            change=matched&(v.ntrace>0)&(v.zero>0)
            summary.append(dict(h=h,role=role,n=len(v),matched_ids=v.st.nunique(),six_hours=ok.sum(),same_signed=matched.sum(),different=(ok&~matched).sum(),traces=(matched&(v.ntrace>0)).sum(),changed_after_clipping=change.sum(),mean_increment=(v.zero-v.arch.clip(lower=0))[change].mean(),max_increment=(v.zero-v.arch.clip(lower=0))[change].max()))
            out.append(v[matched][['st','day','zero']])
    result=pd.concat(out).drop_duplicates().rename(columns=dict(st='station_id',day='valid_date',zero='amount_mm')).sort_values(['station_id','valid_date'])
    assert not result.duplicated(['station_id','valid_date']).any()
    sums=pd.DataFrame(summary);print(sums.to_string(index=False))
    sums.to_csv('hourly_audit.csv',index=False)
    result.to_csv('knmi_replacement.csv.gz',index=False,float_format='%.1f')
if __name__=='__main__':
    if not Path('evenings.csv.gz').exists():process()
    check()
