"""Fixed-site sampling uncertainty for the three-predictor loss attribution."""
from pathlib import Path
import sys,os,json
for key in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np,pandas as pd
from itertools import permutations
from scipy.special import gammaln
def compute(root,h):
    sys.path[:0]=[str(root/'package'),str(root/'rank')]
    from m2_replay import load_cases,csg_crps,softplus
    from rank_weather import weather_weights
    p=root/'package/inputs_local'
    x,y,u,doy,cc,day=load_cases(p,h,with_index=True)
    par=np.asarray(json.loads((p/f'inputs/outputs/models/step{h}_m2_summary.json').read_text())['final_fit']['params'])
    phase=2*np.pi*doy/365.25
    intercept=par[cc]+par[5]*np.sin(phase)+par[6]*np.cos(phase)
    draws=json.loads((p/f'results/step{h}_original_unrestricted_subsets.json').read_text())
    b1,b2,g1,g2=softplus(par[[7,8,10,11]]);s=np.maximum(1,u)
    shift=(softplus(par[12])+1e-6)*s
    def score(m,d,r):
        mu=softplus(intercept+b1*m-b2*d)+1e-6
        var=softplus(par[9]+g1*m+g2*r)+1e-6
        k=mu**2/var;theta=var*s/mu
        ratio=np.exp(gammaln(k+.5)-gammaln(k+1))/np.sqrt(np.pi)
        return csg_crps(np.maximum(0,y-u),shift+u,k,theta,ratio)[0]
    def summaries(a):
        return np.log1p(a.mean(1)/s),(a==0).mean(1),np.log1p(a.std(1,ddof=1)/s)
    f=summaries(x);full=score(*f)
    vals=np.zeros((8,len(x)))
    vals[0]=full
    for ids in draws:
        r=summaries(x[:,ids])
        for k in range(1,8):
            vals[k]+=score(*[r[j] if k&(1<<j) else f[j] for j in range(3)])/len(draws)
    terms=[]
    for j in range(3):
        others=[i for i in (1,2,4) if i!=1<<j]
        masks=[0,*others,sum(others)]
        terms.append(np.average(vals[[b+(1<<j) for b in masks]]-vals[masks],axis=0,weights=[2,1,1,2]))
    a,z,spread=terms
    total=vals[7]-full
    np.testing.assert_allclose(a+z+spread,total,atol=1e-12)
    ref=pd.read_csv(root/'mechanism/decompose.csv').query("lead==@h and stratum=='all'").iloc[0]
    np.testing.assert_allclose(np.mean(terms,axis=1),ref[['mean','zero','spread']].astype(float),atol=1e-11,rtol=0)
    w=weather_weights(pd.date_range('2017-01-01',periods=730))
    den=w@np.bincount(day)
    def avg(v):return np.r_[v.mean(),(w@np.bincount(day,weights=v))/den]
    t=avg(total);assert (t>0).all()
    out=[]
    for key,value in [('spread',avg(spread)),('mean',avg(a)),('dry',avg(z)),('spread_minus_half',avg(spread)-.5*t),('spread_minus_mean',avg(spread)-avg(a)),('spread_fraction',avg(spread)/t),('mean_fraction',avg(a)/t),('above_fraction',avg(total*(y>u))/t)]:
        lo,hi=np.quantile(value[1:],[.025,.975])
        out.append(dict(lead=h,quantity=key,estimate=value[0],lo=lo,hi=hi))
    print(h,out[3:6],flush=True)
    return out
if __name__=='__main__':
    assert not Path(sys.argv[2]).exists()
    result=sum([compute(Path(sys.argv[1]).resolve(),h) for h in (24,48)],[])
    pd.DataFrame(result).to_csv(sys.argv[2],index=False,mode='x',float_format='%.12g')
