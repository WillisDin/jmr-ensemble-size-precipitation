"""Retrospective blocked cross-fitting for ensemble size. Requires restored EUPPBench station extracts."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import argparse, json, os, sys, time
for key in ('OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

SEEDS = (201731,201732,201733)
METRICS = ('L51_51','L51_11','L11_51','L11_11','matched','fixed51','fixed11','refit11','refit51')
@lru_cache(maxsize=1)
def load(root,h):
    sys.path.insert(0,str(root/'models'))
    import csg
    src=root/'package/inputs_local'
    j=json.loads((src/f'inputs/outputs/models/step{h}_m2_summary.json').read_text())
    assert j['chosen_lambda']==j['final_fit']['lambda_l2']==.1
    t=pd.read_csv(root/'models/thresholds.csv')
    u=t[(t.lead==h)&(t.rule=='original')].sort_values('index').q95_mm.to_numpy()
    panel=csg.read(src,h,True)
    dates=pd.DatetimeIndex(panel[0])-pd.Timedelta(hours=h)
    assert dates.equals(pd.date_range('2017-01-01',periods=730))
    x,y,u,c,phi,day,site=csg.split(panel,np.ones(730,bool),u)
    parts=[]
    for name in csg.COUNTRIES:
        with np.load(src/f'evidence/{name}_steps24_48.npz') as p:
            parts.append(p['forecast_tp_m'][...,h//24-1].transpose(2,0,1))
    x=np.maximum(0,np.concatenate(parts,axis=1)[day,site].astype(float)*1000.)
    draws=np.asarray(json.loads((src/f'results/step{h}_original_unrestricted_subsets.json').read_text()))
    assert draws.shape==(100,11) and draws.min()==0 and draws.max()==50
    assert len(y)==84111 and len(np.unique(site))==116 and np.isfinite(x).all()
    return csg,dates,x,y,u,c,phi,day,draws,np.asarray(j['final_fit']['params'])

def score(csg,p,inps,u):
    scale=np.maximum(1.,u)
    excess=np.maximum(0.,inps[0]-u/scale)
    k,t,d,_,_=csg.predict(p,inps)
    r=d+u/scale
    return csg.crps(k,t/r,1.,excess/r,np.flatnonzero(excess))*r*scale

def compute(params):
    root,h,f=params
    start=time.monotonic()
    csg,dates,x,y,u,c,phi,day,draws,hist=load(root,h)
    val=np.flatnonzero(dates.to_period("Q")==dates.to_period("Q").unique()[f])
    train_days=(np.arange(len(dates))<val.min()-7)|(np.arange(len(dates))>val.max()+7)
    train=train_days[day]
    test=(day>=val.min())&(day<=val.max())
    assert len(val)==val.max()-val.min()+1 and not (train&test).any()
    assert np.bincount(c[train]).size==5
    q=str(dates[val[0]].to_period("Q"))
    audit=[]
    pars=[]
    for seed in (0,*SEEDS):
        tr_x=x[train]
        if seed:
            rng=np.random.default_rng(h+seed)
            selected=np.argsort(rng.random((len(dates),51)),axis=1)[:,:11]
            tr_x=np.take_along_axis(tr_x,selected[day[train]],axis=1)
        tr=csg.inputs(tr_x,y[train],u[train],c[train],phi[train])
        sub=csg.short(tr)
        p,info=csg.solve(tr,.1,hist,csg.curvature(hist,sub))
        assert info['converged'] and info['gradient_inf']<1e-5
        audit.append(dict(lead=h,quarter=q,train_size=11 if seed else 51,seed=seed,n_days_train=train_days.sum(),
            n_days_test=len(val),n_test=test.sum(),**info,**{f'p{j}':v for j,v in enumerate(p)}))
        pars.append(p)
    n=np.bincount(day[test]-val[0])
    result=np.zeros((len(n),len(pars)+1,2))
    for ids in [np.arange(51),*draws]:
        j=int(len(ids)==11)
        data=csg.inputs(x[test][:,ids],y[test],u[test],c[test],phi[test])
        for i,p in enumerate([*pars,hist]):
            result[:,i,j]+=np.bincount(day[test]-val[0],weights=score(csg,p,data,u[test]))
    result[:,:,1]/=len(draws)
    assert np.isfinite(result).all() and (result>=0).all()
    print(h,q,sum(n),'elapsed',round(time.monotonic()-start,2),flush=True)
    return audit,result,n

def boot(dates):
    g=np.random.default_rng(20261027)
    quarters=dates.to_period('Q')
    w=np.zeros((5000,len(dates)),dtype=float)
    for q in quarters.unique():
        days=np.flatnonzero(quarters==q)
        n=len(days)
        start=g.integers(0,n,size=(len(w),(n+6)//7,1))
        pos=((start+np.arange(7))%n).reshape(len(w),-1)[:,:n]
        w[:,days]=np.array([np.bincount(a,minlength=n) for a in pos])
        assert (w[:,days].sum(axis=1)==n).all()
    return w

def summarize(root,rows,h,tables):
    fits,parts,counts=zip(*rows)
    days=np.concatenate(parts)
    n=np.concatenate(counts)
    assert n.sum()==84111 and days.shape==(730,5,2)
    # Check historical-coefficient scores by running the same prediction loop against the archive.
    old=pd.read_csv(root/'mechanism/size.csv')
    ref=old[(old.lead==h)&(old.n==11)&(old.metric=='csg')].iloc[0]
    np.testing.assert_allclose(days[:,-1,:].sum(0)/n.sum(),[ref.full,ref['mean']],rtol=0.,atol=1e-9)
    tables['fits'] += sum(fits,[])
    dates=pd.date_range('2017-01-01',periods=len(n))
    q=dates.to_period('Q')
    w=boot(dates)
    for i,seed in enumerate((0,*SEEDS)):
        a,b=days[:,0,:].T
        c,d=(days[:,1:4,:].mean(axis=1) if not seed else days[:,i,:]).T
        values=np.stack([a,b,c,d,d-a,b-a,d-c,d-b,a-c],axis=1)
        mu=values.sum(axis=0)/n.sum()
        sample=(w@values)/(w@n)[:,None]
        lo,hi=np.quantile(sample,[.025,.975],axis=0)
        np.testing.assert_allclose(mu[4],mu[5]+mu[7],atol=1e-12)
        np.testing.assert_allclose(mu[4],mu[6]-mu[8],atol=1e-12)
        for key,m,l,r in zip(METRICS,mu,lo,hi):
            tables['summary'].append(dict(lead=h,seed=seed,metric=key,mean_mm=m,lo_mm=l,hi_mm=r))
        if not seed:
            for period in q.unique():
                pick=q==period
                tables['quarter'].append(dict(lead=h,quarter=str(period),n=n[pick].sum(),**dict(zip(METRICS,values[pick].sum(axis=0)/n[pick].sum()))))
            print(pd.DataFrame(tables['summary'][-len(METRICS):]).to_string(index=False),flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--jobs',type=int,default=3,choices=(1,2,3,4))
    args=ap.parse_args()
    root=args.root.resolve()
    args.output.mkdir(parents=True,exist_ok=False)
    tables={k:[] for k in ('summary','quarter','fits')}
    with ProcessPoolExecutor(args.jobs) as pool:
        for h in (24,48):
            rows=list(pool.map(compute,[(root,h,f) for f in range(8)]))
            summarize(root,rows,h,tables)
    for k,v in tables.items():
        pd.DataFrame(v).to_csv(args.output/f'{k}.csv',index=False,float_format='%.14g')
if __name__=='__main__':
    main()
