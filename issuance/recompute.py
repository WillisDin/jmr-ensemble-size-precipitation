"""Replay analog search and retain the pair sums for a change in output size."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[key]='1'
import numpy as np
import pandas as pd
import json,sys,time
from pathlib import Path

def quantile_score(z,ob,k):
    # ceil(100*(2j-1)/(2k)) - 1 via integer arithmetic
    idx=(100*(2*np.arange(k)+1)-1)//(2*k)
    assert len(np.unique(idx))==k and np.all((0<=idx)&(idx<100))
    q=z[:,idx]
    return np.abs(q-ob[:,None]).mean(1)-(q*(2*np.arange(k)-k+1)).sum(1)/k**2

def amounts(model,x,u,doy,country):
    from alternative.analog import features
    r=np.maximum(1.,u)
    coords=features(x,r,doy)
    values=np.empty((len(x),100))
    for c in np.unique(country):
        a=np.flatnonzero(country==c)
        for i in range(0,len(a),12000):
            j=a[i:i+12000]
            # Identical coordinates always use the same tie break.
            distinct,ix=np.unique(coords[j],axis=0,return_inverse=True)
            result=model.nearest(c,distinct,(100,))
            values[j]=model.values[c][result[ix.reshape(-1)]]*r[j,None]
    return values

def run(root,dest,workers):
    sys.path[:0]=[str(root),str(root/'package'),str(root/'regional')]
    from alternative.analog import Analog
    from m2_replay import load_cases
    from score import inputs,DATES,BRIDGE
    from common import save
    k=root/'package/inputs_local'
    t,tp,obs,_,calendar=inputs(root,root/'regional/private',root)
    eu=pd.read_csv(root/'alternative/results/daily.csv',parse_dates=['init'])
    out=[];diag=[]
    dest.mkdir(parents=True,exist_ok=False)
    for step,h in enumerate([24,48]):
        model=Analog(root,h,workers=workers)
        for sample in ['Europe','regional']:
            start=time.monotonic()
            if sample=='Europe':
                x,y,u,doy,c,j=load_cases(k,h,with_index=True)
                selections=np.array(json.loads((k/f'results/step{h}_original_unrestricted_subsets.json').read_text()))
                source=eu[eu.lead==h].sort_values('init').rename(columns={'a10051':'lf','a10011':'lr','emp51':'rf','emp11':'rr'})
                init=pd.date_range('2017-01-01',periods=730)[j]
                group=np.repeat(sample,len(x))
            else:
                fc=(tp[len(BRIDGE):,:,:,2*step+1]-tp[len(BRIDGE):,:,:,2*step])*1000
                end=DATES+pd.Timedelta(hours=h)
                ix=calendar.get_indexer(end);assert min(ix)>=0
                v=obs[ix];i,a=np.where(np.isfinite(v)&(fc.min(2)>-.1))
                y=v[i,a];x=np.maximum(0,fc[i,a])
                doy=end.day_of_year.to_numpy()[i];u=t[f'q95_{h}'].to_numpy()[a]
                c=t.country.to_numpy()[a].astype(int);init=DATES[i];group=t.group.to_numpy()[a]
                selections=np.loadtxt(root/'external/reference/subsets_1based.csv',delimiter=',',dtype=int)-1
                source=pd.read_csv(root/f'regional/scores/case{h}.csv.gz',parse_dates=['init']).rename(columns={'ana_f':'lf','ana_r':'lr','raw_f':'rf','raw_r':'rr'})
                np.testing.assert_array_equal(a,source.station)
                np.testing.assert_array_equal(init,source.init)
            assert selections.shape==(100,11)
            n=x.shape[1]
            rec={name+tag:np.zeros(len(y),float) for name in ['small','wet_small','wet','bs100','bs11','bs_random','positive'] for tag in ['','_tol']}
            def both(X,reduced=False):
                z=amounts(model,X,u,doy,c)
                z=np.maximum(z-u[:,None],0.)
                z.sort(axis=1)
                if reduced:
                    for tag,tol in [('',0.),('_tol',1.e-9)]:
                        e=z>tol
                        hits=e.sum(1)
                        obs=(y-u>tol).astype(float)
                        small=(hits>0)&(hits<=4)
                        m=(100*(2*np.arange(11)+1)-1)//22
                        mid=e[:,m].mean(1)
                        assert m[-1]==95 and np.array_equal((hits>0)&(mid==0),small)
                        prob=hits/100
                        rec['small'+tag]+=small
                        rec['wet_small'+tag]+=obs*small
                        rec['wet'+tag]+=obs
                        rec['positive'+tag]+=(hits>0)
                        rec['bs100'+tag]+=(prob-obs)**2
                        rec['bs11'+tag]+=(mid-obs)**2
                        rec['bs_random'+tag]+=(prob-obs)**2+prob*(1.-prob)*(100-11)/(11*99)
                b=np.sum(z*(2*np.arange(100)-99),axis=1)/(100*99)
                assert b.min()>-1.e-12
                l=np.abs(z-np.maximum(0.,y-u)[:,None]).mean(1)-.99*b
                ob=np.maximum(0.,y-u)
                return l,b,quantile_score(z,ob,n),quantile_score(z,ob,11)
            lf,bf,qf,_=both(x)
            lr=np.zeros(len(x));br=lr.copy();qr=lr.copy();q11=lr.copy()
            for j,sel in enumerate(selections):
                l,b,hN,h11=both(x[:,sel],True)
                qr+=hN/len(selections);q11+=h11/len(selections)
                lr+=l/len(selections);br+=b/len(selections)
                if j%25==24:print(sample,h,j+1,round(time.monotonic()-start,2),flush=True)
            frame=pd.DataFrame(dict(init=init,group=group,lead=h,n=1,bf=bf,br=br,lf=lf,lr=lr,qf=qf,qr=qr,q11=q11))
            if sample=='Europe':frame=frame.groupby(['init','group','lead']).sum().reset_index()
            for col in ['n','lf','lr']:
                np.testing.assert_allclose(frame[col],source[col],rtol=1e-11,atol=1.e-10)
            for col in ['rf','rr','expected']:frame[col]=source[col].to_numpy()
            frame=frame.groupby(['init','group','lead']).sum().reset_index()
            daycounts=pd.DataFrame(dict(init=init,group=group,lead=h,total=len(selections),**rec)).groupby(['init','group','lead']).sum().reset_index()
            assert np.array_equal(daycounts.total,100*frame.n)
            diag.append(daycounts)
            out.append(frame)
            save(frame,dest/f'{sample}_{h}.csv')
    save(pd.concat(out,ignore_index=True),dest/'daily.csv')
    save(pd.concat(diag,ignore_index=True),dest/'events.csv')
if __name__=='__main__':run(Path(sys.argv[1]).resolve(),Path(sys.argv[2]),int(sys.argv[3]))
