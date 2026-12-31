"""Recalculate conditional paired intervals from archived daily sums."""
from pathlib import Path
import argparse
import sys
import os
for key in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd


def calculate(root, data):
    sys.path.insert(0, str(root/'rank'))
    from rank_weather import weather_weights
    base=pd.read_csv(root/'training/results/daily.csv')
    ref=pd.read_csv(root/'training/results/summary.csv').query('training=="matched"')
    alt=pd.read_csv(data/'daily.csv')
    times=pd.date_range('2017-01-01',periods=730)
    w=np.vstack([np.ones(730),weather_weights(times)])
    assert len(alt)==len(base)==1460 and w.shape==(5001,730)
    cols=['lead','init','n']
    pd.testing.assert_frame_equal(base[cols],alt[cols])
    frame=alt.merge(base, on=cols, validate='one_to_one')
    seedcols=['a201731','a201732','a201733']
    frame['avg11']=frame[seedcols].mean(axis=1)
    rows=[]
    quarters=[]
    for h in (24,48):
        t=frame[frame.lead==h].reset_index(drop=True)
        np.testing.assert_array_equal(t.init,times.strftime('%Y-%m-%d'))
        assert len(t)==730 and t.n.sum()==84111
        numeric=t.drop(columns=['lead','init'])
        assert np.isfinite(numeric).all().all() and numeric.min().min()>=0
        sums=pd.DataFrame(w @ numeric.to_numpy(),columns=numeric.columns)
        m=sums.div(sums.n,axis=0)
        csg=m.fit11_reduced-m.fit51_full
        cs=100*(m.fit51_full/m.raw51-m.fit11_reduced/m.raw11)
        for name,values in [('dL_mm',csg),('change_pp',cs)]:
            target=ref[ref.lead==h].iloc[0]
            np.testing.assert_allclose([values[0],*np.quantile(values[1:],[.025,.975])],
                [target[name+s] for s in ('','_lo','_hi')],atol=1.e-10,rtol=0)
        for col in ['avg11',*seedcols]:
            a,b=m.a0,m[col]
            stats=dict(L51_mm=a,L11_mm=b,dL_mm=b-a,ratio=(b-a)/m.expected_emp,
                       skill51_pct=100*(1-a/m.raw51),skill11_pct=100*(1-b/m.raw11),
                       change_pp=100*(a/m.raw51-b/m.raw11),change_fixed_pp=100*(a-b)/m.raw51,
                       CSG_dL_mm=csg,CSG_change_pp=cs,
                       analog_minus_CSG_dL_mm=b-a-csg,
                       analog_minus_CSG_change_pp=100*(a/m.raw51-b/m.raw11)-cs)
            row={'lead':h,'library':col,'n':int(t.n.sum())}
            for key,v in stats.items():
                row[key]=v[0]
                row[key+'_lo'],row[key+'_hi']=np.quantile(v[1:],[.025,.975])
            rows.append(row)
        for q,p in numeric.groupby(times.to_period('Q')):
            z=p.sum()
            quarters.append(dict(lead=h,quarter=str(q),n=int(z.n),
                                 dL_mm=(z.avg11-z.a0)/z.n,
                                 change_pp=100*(z.a0/z.raw51-z.avg11/z.raw11),
                                 CSG_dL_mm=(z.fit11_reduced-z.fit51_full)/z.n,
                                 CSG_change_pp=100*(z.fit51_full/z.raw51-z.fit11_reduced/z.raw11)))
    return {'summary':pd.DataFrame(rows),'quarters':pd.DataFrame(quarters)}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',nargs='?',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--results',type=Path,default=Path(__file__).resolve().parent/'results')
    parser.add_argument('--write-new',action='store_true',help='Write new summaries without replacing any file')
    args=parser.parse_args()
    for name,t in calculate(args.root.resolve(),args.results).items():
        path=args.results/(name+'.csv')
        if args.write_new:
            t.to_csv(path,index=False,float_format='%.15g',mode='x')
        else:
            pd.testing.assert_frame_equal(t,pd.read_csv(path),atol=1e-10,rtol=0.)
    print('Verified the matched-library analog contrasts, paired intervals and CSG controls.')
