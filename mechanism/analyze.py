"""Paired predictor substitution and spatial cluster bootstrap for the frozen original CSG.
Run from mechanism/, with NumPy, SciPy, pandas and pyarrow.
"""
import numpy as np,pandas as pd, json,sys
from pathlib import Path
from itertools import permutations,product
sys.path.insert(0,'../package')
from m2_replay import *
p=Path('../package/inputs_local')
def clusters(h,dat,M,sid):
    d=dat[['date','station']].copy()
    dates=pd.DatetimeIndex(d.date.unique()).sort_values()
    colidx=np.sort(np.unique(sid))
    lat=np.concatenate([np.load(p/'evidence'/f'{c}_steps24_48.npz')['station_latitude'] for c in COUNTRIES])[colidx]
    lon=np.concatenate([np.load(p/'evidence'/f'{c}_steps24_48.npz')['station_longitude'] for c in COUNTRIES])[colidx]
    x=lon*111.2*np.cos(np.deg2rad(50));y=lat*111.2
    wi,ix=np.unique(dates.to_period('W-SUN'),return_inverse=True)
    n=5000;rng=np.random.default_rng(92087)
    weeks=rng.multinomial(len(wi),np.ones(len(wi))/len(wi),size=n)[:,ix].astype(float)
    prep={}
    for key,a in {'count':np.ones(len(dat)),**M}.items():
        d['v']=a
        tab=d.pivot(index='date',columns='station',values='v')
        assert np.array_equal(colidx,tab.columns)
        prep[key]=weeks@tab.fillna(0).values
    res=[]
    for L in [100,200]:
        for ox,oy in product([0,.5],repeat=2):
            z,idc=np.unique(np.column_stack([np.floor(x/L+ox),np.floor(y/L+oy)]),axis=0,return_inverse=True)
            m=len(z);C=rng.multinomial(m,np.ones(m)/m,size=n)[:,idc]
            den=(C*prep['count']).sum(1)
            for key,a in M.items():
                ci=np.quantile((prep[key]*C).sum(1)/den,[.025,.975])
                res.append(dict(lead=h,metric=key,km=L,shift_x=ox,shift_y=oy,cells=m,max_cell=np.bincount(idc).max(),mean=a.mean(),lo=ci[0],hi=ci[1]))
    return res
if __name__=='__main__':
    comp=[];spatial=[];reps=[]
    for h in [24,48]:
        x,y,u,doy,cc,day=load_cases(p,h,with_index=True)
        dat=pd.read_parquet(p/f'results/step{h}_augmented_scores.parquet').sort_values(['country','date','station'])
        assert np.allclose(dat.obs_mm,y) and np.allclose(dat.q95_mm,u)
        sid=dat.station.to_numpy()
        assert np.array_equal((dat.date-pd.Timestamp('2017-01-01')).dt.days,day+h//24)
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
        def raw(a):
            z=np.maximum(a,u[:,None]);n=z.shape[1]
            pair=np.sort(z,axis=1)@(2*np.arange(n)-n+1)
            ae=np.abs(z-np.maximum(u,y)[:,None]).mean(1)
            return np.array([ae-pair/(n*(n-1)),ae-pair/n**2])
        f=summaries(x);full=score(*f);ref=raw(x)
        assert np.max(abs(full-dat.m2_twcrps_mm.values))<1e-4
        shap=np.zeros((3,len(x)));total=np.zeros(len(x));base=np.zeros_like(ref)
        for k,draw in enumerate(draws):
            z=x[:,draw];r=summaries(z)
            vals=[full]+[score(*[r[j] if b&(1<<j) else f[j] for j in range(3)]) for b in range(1,8)]
            A=np.zeros_like(shap)
            for order in permutations(range(3)):
                b=0
                for j in order:
                    B=b+(1<<j);A[j]+=(vals[B]-vals[b])/6;b=B
            assert np.allclose(A.sum(0),vals[7]-full,atol=1e-12)
            shap+=A/len(draws);total+=(vals[7]-full)/len(draws)
            base+=(raw(z)-ref)/len(draws)
            reps.append(dict(h=h,k=k,mean=A[0].mean(),zero=A[1].mean(),sd=A[2].mean(),all=A.sum(0).mean()))
        assert abs((total-base[0]).mean()-{24:.001312079481,48:.0015771469}[h])<1e-9
        m=dict(D=full-ref[0],CSG=total,adj=total-base[0],emp=total-base[1],mean=shap[0],zero=shap[1],spread=shap[2])
        spatial+=clusters(h,dat,m,sid)
        active=np.bincount(day,weights=np.rint(dat.raw_probability*51),minlength=730)[day]>=255
        for name,ix in [('all',y>=0),('active',active),('quiet',~active),('exceed',y>u),('nonexceed',y<=u)]:
            comp.append(dict(lead=h,stratum=name,n=ix.sum(),**{z:v[ix].mean() for z,v in m.items()}))
        print(comp[-5],flush=True)
    for k,r in [('decompose',comp),('spatial',spatial),('by_draw',reps)]:
        pd.DataFrame(r).to_csv(k+'.csv',index=False)
