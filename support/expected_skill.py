"""Check the effect of averaging the empirical benchmark analytically.
Run with Python 3, pandas and NumPy, from the archive root:
  python -B expected_skill.py . output.csv
The reported unit is percentage points except loss increments (mm).
"""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','NUMEXPR_MAX_THREADS']:
    os.environ[k]='1'
from pathlib import Path
import sys
import numpy as np
import pandas as pd

def boot(panel,dt,cols,length):
    # Calendar-quarter circular blocks. Draw the same indices across methods and sites.
    x=panel.groupby('init')[cols].sum().reindex(dt,fill_value=0).to_numpy()
    assert int(x[:,0].sum())==int(panel.n.sum())
    rng=np.random.default_rng(20261027)
    out=np.zeros((5001,len(cols)))
    out[0]=x.sum(0)
    q=dt.to_period("Q")
    for qq in q.unique():
        a=x[q==qq]
        n=len(a)
        starts=rng.integers(n,size=(5000,(n+length-1)//length))
        use=(starts[:,:,None]+np.arange(length))%n
        out[1:]+=a[use.reshape(5000,-1)[:,:n]].sum(axis=1)
    return out

def compute(root):
    r=root/'regional'
    euro=pd.read_csv(r/'europe/control_daily.csv',parse_dates=['init'])
    orig=pd.read_csv(root/'alternative/results/daily.csv',parse_dates=['init'])
    euro=euro.merge(orig,on=['lead','init','n'],validate='one_to_one')
    pairs={'raw_f':'emp51','raw_r':'emp11','expected_x':'expected_y','adj_f':'adj51'}
    for a,b in pairs.items():np.testing.assert_allclose(euro[a],euro[b],atol=1e-10,rtol=0)
    euro=euro.rename(columns={'expected_x':'expected','csg51':'csg_f','csg11':'csg_r','a10051':'ana_f','a10011':'ana_r'})
    t2=pd.read_csv(r/'europe/comparison.csv').assign(sample='Europe')
    t4=pd.read_csv(r/'inference/summary.csv').query("scheme=='dates' and block==4")
    reference=pd.concat([t2,t4],ignore_index=True).set_index(['sample','lead','method'])
    shortcuts={'CSG':'csg','Analog':'ana','Scaled':'scale'}
    cols=['n','raw_f','raw_r','adj_f','expected','scaled_exp','scale_f','scale_r','csg_f','csg_r','ana_f','ana_r']
    output=[]
    for lead in [24,48]:
        p=pd.read_csv(r/f'scores/case{lead}.csv.gz',parse_dates=['init'])
        dates=pd.date_range('2019-01-01','2022-12-31',freq='4D')
        assert not p.duplicated(['init','station']).any()
        init=p.init.dt.year
        after=init.ne(2021)
        groups={'Europe':euro[euro.lead==lead], 'extra_years':p[after], 'extra_new':p[after & (p.group=='newDE')],
                'extra_NL':p[after & (p.group=='NL')], 'extra_DE':p[after & (p.group=='DE')]}
        for yr in [2019,2020,2021,2022]:
            groups[str(yr)]=p[init.eq(yr)]
            groups[str(yr)+'_newDE']=p[init.eq(yr)&p.group.eq('newDE')]
        for group,d in groups.items():
            if group=='Europe':
                full=51
                dt=pd.date_range('2017-01-01','2018-12-31')
                block=7
            else:
                full=50
                dt=dates[dates.year!=2021] if group.startswith('extra') else dates[dates.year==int(group[:4])]
                block=4
            # E[CRPS_11] can equivalently be recovered from the adjusted full score.
            np.testing.assert_allclose((full/11-1)*(d.raw_f-d.adj_f),d.expected,rtol=0,atol=2e-10)
            m=boot(d,dt,cols,block)
            def avg(key):return m[:,cols.index(key)]/m[:,0]
            r0=avg('raw_f')
            r11=avg('raw_r')
            e11=r0+avg('expected')
            for label,code in shortcuts.items():
                f=avg(code+'_f')
                x=avg(code+'_r')
                y=f+avg('scaled_exp') if label=='Scaled' else x
                reported=100*(f/r0-x/r11)
                den_only=100*(f/r0-x/e11)
                analytic=100*(f/r0-y/e11)
                own=100*(f-y)/r0
                ref=100*y*(1/r0-1/e11)
                np.testing.assert_allclose(own+ref,analytic,atol=1e-11,rtol=0)
                z=reference.loc[(group,lead,label)]
                def band(a):return np.r_[a[0],np.quantile(a[1:],[.025,.975])]
                np.testing.assert_allclose(band(reported),[z.skill_pp,z.skill_pp_lo,z.skill_pp_hi],atol=1e-10,rtol=0)
                if label=='Scaled':
                    np.testing.assert_allclose(band(analytic),[z.expected_input_skill_pp,z.expected_input_skill_pp_lo,z.expected_input_skill_pp_hi],atol=1e-10,rtol=0)
                result=dict(sample=group,lead=lead,method=label,n=int(m[0,0]),runs=len(dt),block=block,raw_increment_mm=avg('expected')[0],own_increment_mm=y[0]-f[0],raw_pct=100*(e11[0]/r0[0]-1),own_pct=100*(y[0]/f[0]-1))
                for key,v in [('sampled',reported),('exact_ref_only',den_only),('exact_available',analytic),('fixed_ref_component',own),('change_ref_component',ref)]:
                    for suffix,val in zip(['','_lo','_hi'],band(v)):result[key+suffix]=val
                output.append(result)
    return pd.DataFrame(output)

if __name__=='__main__':
    result=compute(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('x') as fp:result.to_csv(fp,index=False,float_format='%.15g')
