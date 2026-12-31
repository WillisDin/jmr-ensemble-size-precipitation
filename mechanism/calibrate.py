"""Train a binary calibration curve using only historical out-of-fold forecasts.
No test information in fitting. The event probability alone changes. CSG remains unchanged."""
from pathlib import Path
import numpy as np, pandas as pd, sys,json
sys.path.insert(0,'../models')
import csg
from scipy.optimize import minimize
from scipy.special import expit,gammaincc,logit
root=Path('../package/inputs_local')
out=[]
def get(data,sub,u,p):
    fields=csg.split(data,sub,u)
    x,y,t,_,_,i,j=fields
    k,s,d,_,_=csg.predict(p,csg.normalize(fields))
    return gammaincc(k,(d+t/np.maximum(t,1))/s),1.*(y>t),i,j
def z(p):return logit(np.clip(p,1e-6,1-1e-6))
def fit(p,o):
    v=z(p)
    def obj(a):
        t=a[0]+a[1]*v
        g=expit(t)-o
        return np.mean(np.logaddexp(0,t)-t*o),np.array([np.mean(g),np.mean(g*v)])
    f=minimize(obj,[0.,1.],method='BFGS',jac=True,tol=1e-9)
    assert max(abs(f.jac))<1e-7
    return f.x
for h in [24,48]:
 for rule in ['original','report']:
    def panel(test=False):
        if rule=='original':return csg.read(root,h,test)
        return csg.covered_panel(root,h,Path('../qc/tables/record_mask.csv.gz'),'report',test)
    prefix='direct_' if rule=='report' else ''
    D=panel()
    yr=D[0].astype('datetime64[Y]').astype(int)+1970
    df=pd.read_csv(f'../models/{prefix}cv_folds.csv')
    final=pd.read_csv(f'../models/{prefix}fits.csv')
    final=final[(final.rule==rule)&(final.lead==h)&(final.train_seed==0)&(final.model=='M2')].iloc[0]
    fitrows=df[(df.rule==rule)&(df.lead==h)&(df.penalty==final.penalty)]
    assert len(fitrows)==5
    preds=[]
    for _,r in fitrows.iterrows():
        mask=(yr>=r.year_start)&(yr<=r.year_end)
        u=csg.limits(D[2],~mask,rule)
        a=np.array([r[f'p{i}'] for i in range(13)])
        prob,o,_,_=get(D,mask,u,a)
        assert len(prob)==r.n_valid
        preds.append(np.array([prob,o]))
    ph,oh=np.concatenate(preds,axis=1)
    a,b=fit(ph,oh)
    u=csg.limits(D[2],np.ones(len(yr),bool),rule)
    Test=panel(True)
    p=np.array([final[f'p{i}'] for i in range(13)])
    pr,ev,i,j=get(Test,np.ones(730,bool),u,p)
    q=expit(a+b*z(pr))
    v=(q-ev)**2-(pr-ev)**2
    rng=np.random.default_rng(22391)
    weeks,wi=np.unique(pd.DatetimeIndex(Test[0]).to_period('W-SUN'),return_inverse=True)
    boot=rng.multinomial(len(weeks),np.ones(len(weeks))/len(weeks),size=5000)[:,wi]
    sample=(boot@np.bincount(i,weights=v))/(boot@np.bincount(i))
    for lo,hi in [(0.,1.),(.4,.6),(.6,.8),(.8,1.)]:
        m=(pr>=lo)&((pr<hi) if hi<1 else (pr<=hi))
        out.append(dict(lead=h,rule=rule,n_train=len(ph),intercept=a,slope=b,bin_low=lo,bin_high=hi,n=m.sum(),frequency=ev[m].mean(),p=pr[m].mean(),p_after=q[m].mean(),brier=np.mean((ev[m]-pr[m])**2),brier_after=np.mean((ev[m]-q[m])**2),delta=v[m].mean(),lo=np.quantile(sample,.025) if lo==0 else '',hi=np.quantile(sample,.975) if lo==0 else ''))
pd.DataFrame(out).to_csv('recalibration.csv',index=False)
