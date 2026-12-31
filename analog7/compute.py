"""Retrospective 51- and 11-member operational analog libraries, matched to CSG folds."""
import os
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import time
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def calculate(args):
    root, lead = args
    sys.path[:0] = [str(root / d) for d in ('training', 'models', 'alternative')]
    import csg
    from analog import Analog, features, empirical_loss, COUNTRIES
    from run import load_panel, DATES, QUARTER, SEEDS

    assert tuple(csg.COUNTRIES) == COUNTRIES
    start=time.monotonic()
    x,y,u,c,_,day,_,_,_,_,draws=load_panel(root,lead,csg)
    doy=(DATES+pd.Timedelta(hours=lead)).day_of_year.to_numpy()[day]
    r=np.maximum(u,1.)
    daily=pd.read_csv(root/'training/results/daily.csv').query('lead==@lead').reset_index(drop=True)
    fits=pd.read_csv(root/'matched/results/fits.csv').query('lead==@lead')
    np.testing.assert_array_equal(DATES,pd.to_datetime(daily['init']))
    np.testing.assert_array_equal(np.bincount(day),daily['n'])
    score=np.full((4,len(y)), np.nan)
    for j,seed in enumerate(SEEDS):
        if seed:
            rng=np.random.default_rng(lead+seed)
            chosen=np.argsort(rng.random((730,51)),axis=1)[:,:11]
            members=np.take_along_axis(x,chosen[day],axis=1)
        else:
            members=x
        coords=features(members,r,doy)
        for quarter in pd.unique(QUARTER):
            dates=np.flatnonzero(QUARTER==quarter)
            tr=(day<dates[0]-7)|(day>dates[-1]+7)
            test=QUARTER[day]==quarter
            row=fits[(fits.quarter==quarter)&(fits.seed==seed)].iloc[0]
            assert tr.sum()==row.n_train and test.sum()==row.n_test and row.train_size==members.shape[1]
            assert not np.any(tr & test)
            for k in range(5):
                ids=np.flatnonzero(test & (c==k))
                hist=np.flatnonzero(tr & (c==k))
                assert len(hist)>100 and len(ids)
                # Preserve the historical search, normalization and tie-breaking rule.
                model=Analog.__new__(Analog)
                model.workers=1
                model.cache={}
                model.trees={k:cKDTree(coords[hist],leafsize=32)}
                model.values={k:y[hist]/r[hist]}
                model.priorities={k:np.random.default_rng(20261229+lead+k).permutation(len(hist))}
                subsets=draws if seed else [np.arange(51)]
                # Group duplicate queries within the same library, including all-dry vectors.
                for b in range(0,len(ids),120):
                    rows=ids[b:b+120]
                    v=np.repeat(rows,len(subsets))
                    forecast=x[rows][:,subsets].reshape(len(v),-1)
                    q=features(forecast,r[v],doy[v])
                    unique,inv=np.unique(q,axis=0,return_inverse=True)
                    indices=model.nearest(k,unique,(100,))[inv.reshape(-1)]
                    pred=model.values[k][indices]*r[v,None]
                    loss=empirical_loss(pred,y[v],u[v])
                    if b==0:
                        # Compare one case in each fold/file/library against direct distances.
                        d2=((coords[hist]-q[0])**2).sum(axis=1)
                        ix=np.lexsort((model.priorities[k],d2))[:100]
                        z=np.maximum(0,model.values[k][ix]*r[v[0]]-u[v[0]])
                        direct=np.abs(z-max(y[v[0]]-u[v[0]],0)).mean()-.5*np.abs(z[:,None]-z).mean()
                        np.testing.assert_allclose(loss[0],direct,atol=1e-12,rtol=0)
                    score[j,rows]=loss.reshape(len(rows),len(subsets)).mean(1)
            print(lead,seed,quarter,round(time.monotonic()-start,1),flush=True)
    assert np.isfinite(score).all()
    for i,seed in enumerate(SEEDS):
        daily['a'+str(seed)]=np.bincount(day,weights=score[i])
    return daily[['lead','init','n']+['a'+str(s) for s in SEEDS]]


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--parallel',action='store_true')
    args=parser.parse_args()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    work=[(args.root.resolve(),h) for h in (24,48)]
    if args.parallel:
        with ProcessPoolExecutor(max_workers=2) as pool:
            tasks=list(pool.map(calculate,work))
    else:
        tasks=list(map(calculate,work))
    pd.concat(tasks,ignore_index=True).to_csv(out/'daily.csv',index=False,float_format='%.15g')
