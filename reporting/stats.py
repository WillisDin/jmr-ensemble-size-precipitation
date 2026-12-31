"""Compute paired contrasts with each country-file treatment."""
import os,sys
for k in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_MAX_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import numpy as np
import pandas as pd

def compute(root,results):
    sys.path.insert(0,str(root/'regional'))
    from common import all_metrics,day_weights,quantile
    files=pd.read_csv(results/'file_daily.csv.gz',parse_dates=['init'])
    training=pd.read_csv(results/'training.csv')
    draws=pd.read_csv(results/'file_draws.csv.gz')
    dates=pd.date_range('2017-01-01',periods=730)
    w=day_weights(dates,7)
    cols='n raw_f raw_r adj_f adj_r expected csg_f csg_r ana_f ana_r scale_f scale_r scaled_exp'.split()
    rows=[];byfile=[]
    for h in [24,48]:
        for rule in ['archived','report','drop29']:
            use=files[(files.lead==h)&(files.rule==rule)]
            select=training[(training.lead==h)&(training.country.isin(use.country))&
                      (training.report.eq(0) if rule!='report' else ((training.country!='belgium')|(training.report==1)))]
            assert len(select)==use.country.nunique() and select.n_test.sum()==use.n.sum()
            d=use.groupby('init')[cols].sum()
            assert d.index.equals(dates.as_unit(d.index.unit))
            m=w@d.values
            scores=dict(all_metrics(m,cols))
            f=draws[(draws.lead==h)&(draws.rule==rule)].groupby('draw')[['n','raw','csg','analog','scaled']].sum()
            assert (f.n==m[0,0]).all() and f.index.to_list()==list(range(100))
            if rule=='archived':original=scores
            for method,z in scores.items():
                z['loss_pct']=100*z['delta']/z['L_full']
                z['same_exact_raw']=100*(z['L_full']/z['raw_full']-z['L_11']/(z['raw_full']+z['expected']))
                z['delta_vs_csg']=z['delta']-scores['CSG']['delta']
                z['skill_vs_archive']=z['skill_pp']-original[method]['skill_pp']
                z['delta_vs_archive']=z['delta']-original[method]['delta']
                L=f[method.lower()]/f.n;R=f.raw/f.n
                np.testing.assert_allclose([L.mean(),R.mean()],[z['L_11'][0],z['raw_11'][0]],atol=1e-13,rtol=0)
                mc=100*(L-L.mean()/R.mean()*R).std(ddof=1)/(np.sqrt(len(f))*R.mean())
                rows.append(dict(lead=h,rule=rule,method=method,n=int(m[0,0]),stations=int(select.stations.sum()),
                            training=int(select.n_train.sum()),mc_skill_pp=mc,**quantile(z)))
            for nation,sub in use.groupby('country'):
                sums=sub[cols].sum().to_numpy()[None,:]
                for method,entry in all_metrics(sums,cols):
                    byfile.append(dict(lead=h,rule=rule,country=nation,method=method,n=int(sums[0,0]),
                                 **{k:v[0] for k,v in entry.items()}))
    return pd.DataFrame(rows),pd.DataFrame(byfile)

if __name__=='__main__':
    root=Path(sys.argv[1]);results=Path(sys.argv[2])
    a,b=compute(root,results)
    for data,name in [(a,'summary.csv'),(b,'by_file.csv')]:
        data.to_csv(results/name,index=False,mode='x',float_format='%.15g')
    print(a[['lead','rule','method','n','delta','skill_pp','skill_pp_lo','skill_pp_hi','fixed_pp']].round(6).to_string(index=False))
