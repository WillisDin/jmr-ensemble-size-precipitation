"""Scoring shared by the archived European and new gridded tests. Units are mm."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd

COUNTRIES=('austria','belgium','france','germany','netherlands')
GROUPS=('NL','DE','newDE')
def gain_data(root,h):
    """Fixed ratios of training totals. Clipping and complete-case masks match the historical fit."""
    src=Path(root)/'package/inputs_local/evidence'
    k=h//24-1
    with np.load(src/'official_reforecast_coordinates.npz') as z:
        assert z['step'][z['selected_step_indices']][k]==h
        cal=z['valid_time'][:,:,k].astype('datetime64[Y]').astype(int)+1970
        mask=(cal>=1997)&(cal<=2016)
    assert mask.sum()==4074
    records=[]
    for c,label in enumerate(COUNTRIES):
        with np.load(src/f'{label}_steps24_48.npz') as z:
            x=z['reforecast_tp_m'][...,k].transpose(1,3,0,2)[mask].astype(float)*1000
            y=z['reforecast_obs_tp_m'][:,:,k,:][mask].astype(float)*1000
        good=np.isfinite(y)&np.isfinite(x).all(2)&(x.min(2)>-.1)
        sumy=np.maximum(y[good],0).sum()
        sumx=np.maximum(x[good],0).mean(1).sum()
        records.append(dict(lead=h,code=c,country=label,n=good.sum(),observed_sum=sumy,forecast_sum=sumx,scale=sumy/sumx))
    out=pd.DataFrame(records)
    assert out.n.sum()=={24:463537,48:463536}[h]
    return out

def discrete(x,y,u):
    """Empirical and adjusted tail CRPS plus B/[m(m-1)] for the current m."""
    z=np.sort(np.maximum(x-u[:,None],0.),axis=1)
    m=z.shape[1]
    obs=np.maximum(y-u,0.)
    a=np.abs(z-obs[:,None]).mean(1)
    b=(z*(2*np.arange(m)+1-m)).sum(1)/(m*(m-1))
    return a-b*(m-1)/m,a-b,b

def all_metrics(mat,labels):
    def v(key):return mat[:,labels.index(key)]
    N=v('n')
    r0=v('raw_f')/N;r1=v('raw_r')/N;adj=v('adj_f')/N;ds=v('expected')/N
    assert (ds>0).all() and (N>0).all()
    for key,label in [('csg','CSG'),('ana','Analog'),('scale','Scaled')]:
        if key+'_f' not in labels:continue
        a=v(key+'_f')/N; b=v(key+'_r')/N
        c=dict(L_full=a,L_11=b,delta=b-a,ratio=(b-a)/ds,D=a-adj,
               S_full=100*(1-a/r0),S_11=100*(1-b/r1),skill_pp=100*(a/r0-b/r1),
               fixed_pp=100*(a-b)/r0,D_emp=a-r0,D_common=b-r0,D_11_adj=b-v('adj_r')/N,
               raw_full=r0,raw_11=r1,expected=ds)
        if label=='Scaled':
            exact=v('scaled_exp')/N
            c.update(exact=exact,exact_ratio=exact/ds,expected_input_skill_pp=100*(a/r0-(a+exact)/(r0+ds)))
        yield label,c

def quantile(s):
    d={}
    for k,v in s.items():
        d[k]=v[0];d[k+'_lo'],d[k+'_hi']=np.quantile(v[1:],[.025,.975])
    return d

def day_weights(dt,length,seed=20261027):
    rnd=np.random.default_rng(seed)
    w=np.zeros((5001,len(dt)));w[0]=1
    q=pd.DatetimeIndex(dt).to_period('Q')
    for k in q.unique():
        ids=np.flatnonzero(q==k);n=len(ids)
        idx=((rnd.integers(n,size=(5000,-(-n//length),1))+np.arange(length))%n).reshape(5000,-1)[:,:n]
        w[1:,ids]=np.bincount((idx+np.arange(5000)[:,None]*n).ravel(),minlength=5000*n).reshape(5000,n)
    assert (w.sum(1)==len(dt)).all()
    return w

def simple(x,y,u,factors,country,draws):
    """A control with the same number of output and input members."""
    gain=factors[country][:,None]
    N=x.shape[1]
    r,f,b=discrete(x,y,u);a,af,c=discrete(x*gain,y,u)
    delta=1/11-1/N
    assert np.max(np.abs(a-af-c/N))<1.e-12
    ans=dict(n=np.ones(len(y)),raw_f=r,adj_f=f,expected=b*delta,scale_f=a,scaled_exp=c*delta,
             scale_r=np.zeros(len(y)),raw_r=np.zeros(len(y)),adj_r=np.zeros(len(y)))
    rr=[]
    for j,draw in enumerate(draws):
        X=x[:,draw]
        p,q,_=discrete(X,y,u)
        L,_,_=discrete(X*gain,y,u)
        ans['raw_r']+=p/len(draws);ans['adj_r']+=q/len(draws);ans['scale_r']+=L/len(draws)
        rr.append([j,p.mean(),q.mean(),L.mean()])
    return ans,np.asarray(rr)

def save(frame,path):
    frame.to_csv(path,index=False,float_format='%.15g',compression={'method':'gzip','mtime':0} if str(path).endswith('.gz') else None)
