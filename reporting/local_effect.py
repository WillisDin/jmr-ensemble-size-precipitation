"""Diagnostic of site-file dependence, using the pooled analysis date weights."""
import os,sys
for k in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_MAX_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import numpy as np,pandas as pd

def calculate(root,results):
    sys.path.insert(0,str(root/'regional'))
    from common import day_weights,quantile
    daily=pd.read_csv(results/'file_daily.csv.gz',parse_dates=['init'])
    points=pd.read_csv(results/'by_file.csv').query("method=='Scaled'").set_index(['lead','country','rule'])
    w=day_weights(pd.date_range('2017-01-01',periods=730),7)
    answers=[];seen={}
    for (h,nation,rule),s in daily[(daily.rule=='archived')|((daily.rule=='report')&(daily.country=='belgium'))].groupby(['lead','country','rule']):
        cols=['n','raw_f','raw_r','expected','scale_f','scale_r','scaled_exp']
        n,r1,r2,inc,s1,s2,delta=(w@s.sort_values('init')[cols].to_numpy()).T
        assert np.min(n)>0 and np.min(r1)>0 and np.min(r2)>0
        change=100*(s1/r1-s2/r2)
        exact=100*(s1/r1-(s1+delta)/(r1+inc))
        z=points.loc[h,nation,rule]
        np.testing.assert_allclose([change[0],exact[0]],[z.skill_pp,z.expected_input_skill_pp],rtol=0,atol=1.e-10)
        fields=dict(skill_pp=change,analytic_pp=exact,delta=(s2-s1)/n)
        if rule=='archived':seen[h,nation]=change
        else:
            assert nation=='belgium'
            fields['change_from_archived_pp']=change-seen[h,nation]
        answers.append(dict(lead=h,country=nation,rule=rule,n=int(n[0]),**quantile(fields)))
    return pd.DataFrame(answers)

if __name__=='__main__':
    root=Path(sys.argv[1]);res=Path(sys.argv[2])
    a=calculate(root,res)
    a.to_csv(res/'scale_files.csv',index=False,mode='x',float_format='%.15g')
    print(a.round(5).to_string(index=False))
