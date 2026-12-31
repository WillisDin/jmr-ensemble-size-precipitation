"""Memberwise control in the European sample. Run from the root of the research archive."""
import sys,os
for k in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from common import *
if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    dst=Path(sys.argv[2]);dst.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(root/'package'))
    from m2_replay import load_cases
    src=root/'package/inputs_local'
    result=[];tables=[];days=[];selections=[]
    for h in [24,48]:
        f=gain_data(root,h)
        print(f[['lead','country','n','scale']].to_string(index=False),flush=True)
        tables.append(f)
        x,y,u,doy,c,day=load_cases(src,h,with_index=True)
        draws=np.array(json.loads((src/f'results/step{h}_original_unrestricted_subsets.json').read_text()))
        metrics,ss=simple(x,y,u,f.scale.values,c,draws)
        table=pd.DataFrame(ss,columns=['draw','raw_emp','raw_adj','scaled']);table.insert(0,'lead',h);selections.append(table)
        d=pd.DataFrame(metrics).groupby(day).sum()
        dt=pd.date_range('2017-01-01',periods=730)
        training=pd.read_csv(root/'training/results/daily.csv').query('lead==@h')
        assert np.allclose(d.raw_f,training.raw51,atol=1e-10,rtol=0)
        assert np.allclose(d.raw_r,training.raw11,atol=1e-10,rtol=0)
        assert np.allclose(d.expected,training.expected_emp,atol=1e-10,rtol=0)
        assert np.array_equal(d.n,training.n)
        for label,m in all_metrics(day_weights(dt,7)@d.values,list(d.columns)):
            result.append(dict(lead=h,n=len(y),method=label,**quantile(m)))
        d['init']=dt;d['lead']=h;days.append(d)
    for data,name in [(pd.DataFrame(result),'control'),(pd.concat(tables),'multipliers'),(pd.concat(days),'control_daily'),(pd.concat(selections),'control_draws')]:
        save(data,dst/(name+'.csv'))
