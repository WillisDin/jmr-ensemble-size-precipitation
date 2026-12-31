"""Retrospective common-threshold check. Run python -B extra/thresholds.py ROOT NEW_CSV."""
from pathlib import Path
import os,sys,json
for k in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

def weights():
    quarters=pd.date_range('2017-01-01',periods=730).to_period('Q')
    rng=np.random.default_rng(20261027)
    result=np.zeros((5000,len(quarters)))
    for q in quarters.unique():
        idx=np.flatnonzero(quarters==q)
        n=len(idx)
        start=rng.integers(0,n,(len(result),-(-n//7),1))
        sample=((start+np.arange(7))%n).reshape(len(result),-1)[:,:n]
        result[:,idx]=np.array([np.bincount(a,minlength=n) for a in sample])
    return result

def experiment(args):
    path,h,cut=args
    root=path/'package'/'inputs_local'
    sys.path.insert(0,str(path/'package'))
    from m2_replay import load_cases,evaluate
    x,y,u,doy,c,day=load_cases(root,h,with_index=True)
    assert x.shape==(84111,51) and len(np.unique(day))==730
    p=np.array(json.loads((root/f'inputs/outputs/models/step{h}_m2_summary.json').read_text())['final_fit']['params'])
    phi=doy*2*np.pi/365.25
    intercept=p[c]+p[5]*np.sin(phi)+p[6]*np.cos(phi)
    draws=json.loads((root/f'results/step{h}_original_unrestricted_subsets.json').read_text())
    assert len(draws)==100 and all(len(set(a))==11 for a in draws)
    scale=np.maximum(u,1)
    t=u if cut=='local95' else np.full_like(u,float(cut))
    obs=np.maximum(0,y-t)
    def losses(a):
        l=evaluate(a,y,t,scale,intercept,p,True)
        z=np.maximum(a-t[:,None],0)
        m=a.shape[1]
        adj=np.abs(z-obs[:,None]).mean(1)-(np.sort(z,axis=1)@(2*np.arange(m)+1-m))/(m*(m-1))
        return np.array([l,adj,l-adj])
    f=losses(x)
    total=np.zeros_like(f)
    d=[]
    for ids in draws:
        reduced=losses(x[:,ids])
        total+=reduced
        d.append(reduced[-1].mean())
    mean=total/len(draws)
    w=weights()
    den=w@np.bincount(day)
    assert den.min()>0
    out=dict(lead=h,cut=cut,n=len(y),above_strict=int((y>t).sum()),above_tol_1em9=int((y>t+1e-9).sum()),reversals=int((np.array(d)*f[2].mean()<0).sum()))
    for j,key in enumerate(('csg','adjusted_raw','D')):
        diff=mean[j]-f[j]
        lo,hi=np.quantile((w@np.bincount(day,weights=diff))/den,[.025,.975])
        out.update({key+'_full':f[j].mean(),key+'_reduced':mean[j].mean(),key+'_shift':diff.mean(),key+'_lo':lo,key+'_hi':hi})
    if cut=='local95':
        ref=pd.read_csv(path/'mechanism/size.csv').query("lead==@h and n==11").set_index('metric')
        assert abs(out['csg_shift']-ref.loc['csg','change'])<1e-10
        assert abs(out['D_shift']-ref.loc['d_adj','change'])<1e-10
        assert out['reversals']==ref.loc['d_adj','flips']
    if cut=='0':
        ref=pd.read_csv(root/'results/model_scores.csv').query("lead==@h").set_index('model')
        assert abs(out['csg_full']-ref.loc['M2','crps_mm'])<1e-8
        assert abs(out['adjusted_raw_full']-ref.loc['RAW adjusted','crps_mm'])<1e-8
    print(h,cut,out['above_strict'],out['csg_shift'],out['csg_lo'],out['csg_hi'],out['reversals'],flush=True)
    return out

if __name__=='__main__':
    folder=Path(sys.argv[1]).resolve()
    dest=Path(sys.argv[2])
    assert not dest.exists()
    jobs=[(folder,h,cut) for h in (24,48) for cut in ('local95','0','5','10')]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(experiment,jobs))
    pd.DataFrame(results).to_csv(dest,index=False,mode='x')
