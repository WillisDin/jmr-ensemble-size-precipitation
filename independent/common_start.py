"""Check two 11-outcome issuance rules against the same initial 100 outcomes.
Use from archive root: python -B independent/common_start.py .
"""
import os,sys
for k in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np,pandas as pd
from pathlib import Path
def reindex_boot(panel,l):
    """Paired temporal bootstrap with quarter-wise circular blocks. The same 
    block index is applied to all daily scores. Sum cases, never daily means."""
    rng=np.random.default_rng(20261027)
    ans=np.zeros((5001,len(panel.columns)))
    ans[0]=panel.sum()
    for key,quarter in panel.groupby([panel.index.year,panel.index.quarter]):
        n=len(quarter)
        starts=rng.integers(low=0,high=n,size=(5000,(n+l-1)//l))
        arr=quarter.to_numpy()
        K=n//l
        # Precompute all distinct contiguous l-day sums before sampling.
        sums=sum(np.roll(arr,-j,axis=0) for j in range(l))
        ans[1:]+=sums[starts[:,:K]].sum(axis=1)
        if n%l:
            partial=sum(np.roll(arr,-j,axis=0) for j in range(n%l))
            ans[1:]+=partial[starts[:,K]]
    return pd.DataFrame(ans,columns=panel.columns)
def ci(v):return np.r_[v.iloc[0],np.percentile(v.iloc[1:],[2.5,97.5])]
def num(dct):
    return {k+s:v for k,a in dct.items() for s,v in zip(['','_lo','_hi'],ci(a))}
def score(L,R):return 100*(R-L)/R
def forecast_sets(d):
    t=pd.date_range('2019-01-01','2022-12-31',freq='4D')
    for sample,dates,n in [('Europe',pd.date_range('2017-01-01','2018-12-31'),51),('extra_years',t[t.year!=2021],50),('extra_new',t[t.year!=2021],50)]:
        sub=d[d.init.isin(dates)]
        if n==51:assert set(sub.group)=={'Europe'}
        else:assert set(sub.group)=={'DE','newDE','NL'}
        if sample=='extra_new':sub=sub[sub.group=='newDE']
        for lead in (24,48):
            ts=sub[sub.lead==lead].groupby('init').sum(numeric_only=True).reindex(dates)
            assert (ts.n>0).all()
            yield sample,lead,n,ts
def calculate(root):
    d=pd.read_csv(root/'issuance'/'daily.csv',parse_dates=['init'])
    reported=pd.read_csv(root/'issuance'/'summary.csv').set_index(['sample','lead','reference'])
    answers=[]
    for sample,h,n,ts in forecast_sets(d):
        z=reindex_boot(ts,7 if n==51 else 4)
        # Hypergeometric correction directly from the integral of F(1−F).
        def random_loss(L,B,k):return L+(B*99/100)*((100-k)/(99*k))
        random11=random_loss(z.lr,z.br,11)
        randfull=random_loss(z.lf,z.bf,n)
        randfixed=random_loss(z.lr,z.br,n)
        for kind,r in [('paired',z.rr),('analytical',z.rf+z.expected)]:
            baseline=score(z.lf,z.rf)
            sf_rand=score(randfull,z.rf)
            sf_quad=score(z.qf,z.rf)
            sr_rand=score(random11,r)
            sr_quad=score(z.q11,r)
            sf_l=score(z.lr,r)
            df=sf_l-baseline
            rr=sr_rand-sf_rand
            qq=sr_quad-sf_quad
            orig=reported.loc[sample,h,kind]
            for key,term in {'fixed100':df,'matched':rr,'quantile_matched':qq,'paired_methods':rr-qq,'fixedN':score(randfixed,r)-sf_rand,'quantile_fixed':score(z.qr,r)-sf_quad,'output_effect':sr_rand-score(randfixed,r),'quantile_output_effect':sr_quad-score(z.qr,r)}.items():
                np.testing.assert_allclose(ci(term),[orig[key+ext] for ext in ('','_lo','_hi')],rtol=0,atol=1.e-10)
            choices=dict(full100_skill=baseline,r11_skill=sr_rand,q11_skill=sr_quad,original_change=df,
                          random_change=sr_rand-baseline,quantile_change=sr_quad-baseline,quantile_minus_random=sr_quad-sr_rand,
                          fullrule_difference=sf_quad-sf_rand,random_vs_100=sr_rand-sf_l,quantile_vs_100=sr_quad-sf_l,
                          random_loss_delta=(random11-z.lf)/z.n,quantile_loss_delta=(z.q11-z.lf)/z.n,
                          quantile_loss_advantage=(random11-z.q11)/z.n,random_fixed_ref_pp=100*(z.lf-random11)/z.rf,
                          quantile_fixed_ref_pp=100*(z.lf-z.q11)/z.rf)
            answers.append(dict(sample=sample,lead=h,n=int(z.n[0]),reference=kind,**num(choices)))
    return pd.DataFrame(answers)
if __name__=='__main__':
    f=calculate(Path(sys.argv[1]));print(f[f.reference=='paired'][['sample','lead','random_change','random_change_lo','random_change_hi','quantile_change','quantile_change_lo','quantile_change_hi','quantile_minus_random','quantile_minus_random_lo','quantile_minus_random_hi']].round(4).to_string(index=False))
    out=Path(__file__).resolve().parent/'common_start.csv'
    if out.exists():pd.testing.assert_frame_equal(f,pd.read_csv(out),atol=1e-10,rtol=1e-9,check_dtype=False)
    else:f.to_csv(out,index=False,float_format='%.15g')
