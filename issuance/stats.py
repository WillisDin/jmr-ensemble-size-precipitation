"""Offline verification of the within-method representation experiment."""
import os,sys
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np,pandas as pd
def run(root,source):
    sys.path.insert(0,str(root/'regional'))
    from common import day_weights,quantile
    from extract import DATES
    s=pd.read_csv(root/'regional/inference/summary.csv').query("block==4 and scheme=='dates'")
    eu=pd.read_csv(root/'regional/europe/comparison.csv').assign(sample='Europe')
    ref=pd.concat([s,eu]).query("method=='Analog'").set_index(['sample','lead'])
    daily=pd.read_csv(source,parse_dates=['init'])
    assert len(daily)==2*(730+3*366) and not daily.duplicated(['init','lead','group']).any()
    cols='n bf br lf lr rf rr expected qf qr q11'.split()
    rows=[]
    for sample in ['Europe','extra_years','extra_new']:
        N=51 if sample=='Europe' else 50
        times=pd.date_range('2017-01-01',periods=730) if N==51 else DATES[DATES.year!=2021]
        g=['Europe'] if N==51 else (['newDE'] if sample=='extra_new' else ['NL','DE','newDE'])
        for h in [24,48]:
            df=daily[daily.group.isin(g)&(daily.lead==h)&daily.init.isin(times)]
            assert len(df)==len(g)*len(times)
            data=df.groupby('init')[cols].sum().reindex(times)
            m=day_weights(times,7 if N==51 else 4)@data.values
            n,bf,br,lf,lr,rf,rr,inc,qf,qr,q11=(m/m[:,0:1]).T
            # b = sum over all unordered pairs of absolute excess differences / (100*99)
            fn=lf+(1/N-1/100)*bf
            rn=lr+(1/N-1/100)*br
            r11=lr+(1/11-1/100)*br
            assert np.min(br)>0
            for key,r in [('paired',rr),('analytical',rf+inc)]:
                q=dict(quantile_fixed=100*(qf/rf-qr/r),quantile_matched=100*(qf/rf-q11/r),quantile_output_effect=100*(qr-q11)/r,
                       quantile_cost=q11-qr,quantile_full=qf,quantile_reduced=q11,paired_methods=100*(fn/rf-r11/r-qf/rf+q11/r),
                       fixed100=100*(lf/rf-lr/r),fixedN=100*(fn/rf-rn/r),matched=100*(fn/rf-r11/r),
                       output_effect=100*(rn-r11)/r,loss_fixedN=rn-fn,loss_matched=r11-fn,
                       added_loss=r11-rn,fullN=fn,full100=lf,reduced100=lr,reducedN=rn,reduced11=r11,
                       raw_full=rf,raw_reduced=r,mean_B_full=bf,mean_B_reduced=br)
                np.testing.assert_allclose(q['output_effect'],q['matched']-q['fixedN'],rtol=0,atol=1.e-12)
                np.testing.assert_allclose(q['added_loss'],(1/11-1/N)*br,rtol=0,atol=1.e-12)
                z=quantile(q)
                old=ref.loc[sample,h]
                if key=='paired':
                    for extra in ('','_lo','_hi'):
                        assert abs(z['fixed100'+extra]-old['skill_pp'+extra])<1e-8
                    assert int(m[0,0])==(84111 if N==51 else old.n)
                rows.append(dict(sample=sample,lead=h,n=int(m[0,0]),N=N,reference=key,**z))
    return pd.DataFrame(rows)
if __name__=='__main__':
    results=run(Path(sys.argv[1]),Path(sys.argv[2]))
    if len(sys.argv)>3:
        dst=Path(sys.argv[3]);assert not dst.exists()
        results.to_csv(dst,index=False,float_format='%.14g')
    else:
        pd.testing.assert_frame_equal(results,pd.read_csv(Path(sys.argv[2]).with_name('summary.csv')),check_dtype=False,atol=1e-10,rtol=1e-9)
    print(results[['sample','lead','reference','fixed100','fixedN','matched','matched_lo','matched_hi','output_effect','added_loss']].round(6).to_string(index=False))
