"""Check strict > vs >1e-9 mm excess. Rebuild episode deletions and above-threshold share.
Use python -B ties.py PATH_TO_RESTORED_ARCHIVE NEW_CSV
"""
from pathlib import Path
import os,sys,json
for e in ['OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[e]='1'
import numpy as np, pandas as pd

def analyze(root,h):
    src=root/'package/inputs_local'
    sys.path.insert(0,str(root/'models'))
    import csg
    table=pd.read_csv(root/'models/thresholds.csv')
    q=table[(table.lead==h)&(table.rule=='original')].sort_values('index').q95_mm.values
    panel=csg.read(src,h,True)
    x,y,u,c,phi,days,j=csg.split(panel,np.ones(len(panel[0]),bool),q)
    # Promote forecast amounts before converting m to mm, as in the original case replay.
    parts=[]
    for name in csg.COUNTRIES:
        with np.load(src/f'evidence/{name}_steps24_48.npz') as data:
            parts.append(data['forecast_tp_m'][...,h//24-1].transpose(2,0,1))
    x=np.maximum(0,np.concatenate(parts,axis=1)[days,j].astype(float)*1000.)
    dates=panel[0]
    assert len(y)==84111 and len(dates)==730 and np.array_equal(dates[1:]-dates[:-1],np.full(len(dates)-1,np.timedelta64(1,'D')))
    p=np.array(json.loads((src/f'inputs/outputs/models/step{h}_m2_summary.json').read_text())['final_fit']['params'])
    draws=json.loads((src/f'results/step{h}_original_unrestricted_subsets.json').read_text())
    assert len(draws)==100
    scale=np.maximum(1.,u)
    def scores(forecasts):
        k,t,d,_,_=csg.predict(p,csg.inputs(forecasts,y,u,c,phi))
        Y=np.maximum(y-u,0)
        H=d+u/scale
        L=csg.crps(k,t/H,1,Y/(scale*H),np.flatnonzero(Y))*H*scale
        z=np.sort(np.maximum(forecasts-u[:,None],0),axis=1)
        m=z.shape[1]
        r=np.arange(1,m)
        raw=np.mean(np.abs(z-Y[:,None]),axis=1)-np.sum(np.diff(z,axis=1)*(r*(m-r)),axis=1)/(m*(m-1))
        return L,L-raw
    full,base=scores(x)
    daily=[np.bincount(days,weights=base)]
    delta=np.zeros_like(full)
    for ids in draws:
        reduced,D=scores(x[:,ids])
        daily.append(np.bincount(days,weights=D))
        delta+=(reduced-full)/len(draws)
    daily=np.array(daily)
    nday=np.bincount(days)
    summaries=[]
    old=None
    for epsilon in (0.,1.e-9):
        exceed=(y-u)>epsilon
        active=np.bincount(days,weights=exceed)>=5
        removed=' '.join(map(str,dates[old&~active])) if old is not None else ''
        old=active
        edges=np.diff(np.r_[0,active,0].astype(int))
        starts,stops=np.where(edges==1)[0],np.where(edges==-1)[0]
        shifts=[]
        reversals=[]
        key={}
        for i,k in zip(starts,stops):
            losses=(daily.sum(1)-daily[:,i:k].sum(1))/(len(y)-nday[i:k].sum())
            flips=(losses[1:]*losses[0]<0).sum()
            shifts.append(losses[1:].mean()-losses[0])
            reversals.append(flips)
            if str(dates[i]) in ('2017-01-12','2018-08-10'):
                prefix='jan' if str(dates[i])=='2017-01-12' else 'aug'
                key[prefix+'_start']=str(dates[i])
                key[prefix+'_end']=str(dates[k-1])
                key[prefix+'_flips']=flips
        ref=pd.read_csv(root/'package/tables/unrestricted.csv')
        ref=ref[(ref.lead==h)&(ref.removed=='episode')]
        if epsilon==0:
            assert len(ref)==len(starts)==116
            np.testing.assert_array_equal(np.asarray(ref.start),dates[starts].astype(str))
            np.testing.assert_array_equal(np.asarray(ref.opposite_to_full),reversals)
            np.testing.assert_allclose(np.asarray(ref.mean_shift),shifts,atol=1e-12,rtol=0.)
        summaries.append(dict(lead=h,epsilon_mm=epsilon,n=len(y),exceeds=exceed.sum(),
                         share_above=delta[exceed].sum()/delta.sum(),active_days=active.sum(),
                         dates_no_longer_active=removed,episodes=len(starts),
                         min_Dshift=min(shifts),max_Dshift=max(shifts),
                         min_flips=min(reversals),max_flips=max(reversals),
                         n_zero_flips=np.sum(np.array(reversals)==0),**key))
    return summaries

if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    pd.DataFrame(analyze(root,24)+analyze(root,48)).to_csv(sys.argv[2],index=False,mode='x')
