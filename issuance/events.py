"""Effect of issuing 11 quantiles on probabilities of exceeding local thresholds."""
from pathlib import Path
import numpy as np,pandas as pd
import sys
def compute(root):
    sys.path.insert(0,str(root/'regional'))
    from common import day_weights,quantile
    from extract import DATES
    here=root/'issuance'
    d=pd.read_csv(here/'events.csv',parse_dates=['init'])
    z=pd.read_csv(here/'daily.csv',parse_dates=['init'])
    assert d[['init','group','lead']].equals(z[['init','group','lead']])
    np.testing.assert_array_equal(d.total,100*z.n)
    rows=[]
    for sample,times,groups,k in [
        ('Europe',pd.date_range('2017-01-01',periods=730),['Europe'],7),
        ('extra_years',DATES[DATES.year!=2021],['NL','DE','newDE'],4),
        ('extra_new',DATES[DATES.year!=2021],['newDE'],4)]:
        w=day_weights(times,k)
        for h in (24,48):
            q=d[d.group.isin(groups)&(d.lead==h)&d.init.isin(times)].groupby('init').sum(numeric_only=True).reindex(times)
            assert (q.total>0).all()
            for tag in ('','_tol'):
                fields=['total']+[s+tag for s in ('positive','small','wet_small','wet','bs100','bs11','bs_random')]
                n,p,s,v,y,b,bq,br=(w@q[fields].values).T
                assert ((s<=p)&(v<=s)&(v<=y)&(p<=n)&(v>0)&(br>=b)).all()
                stats=quantile(dict(small_pct=100*s/n,observed_pct=100*v/s,
                   share_wet_pct=100*v/y,bs100=b/n,bs11=bq/n,bs_random=br/n,
                   quantile_minus_100=(bq-b)/n,quantile_minus_random=(bq-br)/n))
                rows.append(dict(sample=sample,lead=h,tolerance_mm=1.e-9 if tag else 0.,n=int(n[0]/100),draws=100,
                     small=int(s[0]),wet_small=int(v[0]),wet=int(y[0]),**stats))
    return pd.DataFrame(rows)
if __name__=='__main__':
    result=compute(Path(sys.argv[1]))
    out=Path(sys.argv[2])
    if out.is_file():pd.testing.assert_frame_equal(result,pd.read_csv(out),atol=1e-10,rtol=1e-9,check_dtype=False)
    else:result.to_csv(out,index=False,float_format='%.15g')
    print(result[['sample','lead','tolerance_mm','small_pct','observed_pct','share_wet_pct','bs100','bs11','bs_random','quantile_minus_100_lo','quantile_minus_100_hi']].round(7).to_string(index=False))
