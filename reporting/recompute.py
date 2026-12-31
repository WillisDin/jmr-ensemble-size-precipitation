"""Rebuild daily score totals from the input archive and archived CSG refits."""
import os,sys,json
for k in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_MAX_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor

def prepare(root,h):
    """Build six file panels: four unmodified files and two versions of the Belgian file."""
    from alternative.analog import Analog,COUNTRIES,features
    src=root/'package/inputs_local/evidence'
    rep=pd.read_csv(root/'qc/tables/record_mask.csv.gz',parse_dates=['valid_time'])
    assert not rep.duplicated(['valid_time','station_id']).any()
    k=h//24-1
    with np.load(src/'official_reforecast_coordinates.npz') as z:
        assert z['step'][z['selected_step_indices']][k]==h
        d=z['valid_time'][:,:,k].astype('datetime64[D]')
        use=(d>=np.datetime64('1997-01-01'))&(d<np.datetime64('2017-01-01'))
        d=d[use]
    assert len(d)==len(np.unique(d))==4074
    def dayofyear(t):return (t-t.astype('datetime64[Y]').astype('datetime64[D]')).astype(int)+1
    xday=dayofyear(d)
    dt=np.arange(np.datetime64('2017-01-01'),np.datetime64('2019-01-01'))
    dates=dt+h//24
    for c,label in enumerate(COUNTRIES):
        with np.load(src/f'{label}_steps24_48.npz',allow_pickle=False) as z:
            st=z['station_id']
            assert z['step_hours'][k]==h
            np.testing.assert_array_equal(dt,z['forecast_time_ns'].astype('datetime64[ns]').astype('datetime64[D]'))
            xt=z['reforecast_tp_m'][...,k].transpose(1,3,0,2)[use].astype(float)*1000
            yt0=z['reforecast_obs_tp_m'][:,:,k,:][use].astype(float)*1000
            xe=z['forecast_tp_m'][...,k].transpose(2,0,1).astype(float)*1000
            ye0=z['forecast_obs_tp_m'][:,k,:].astype(float)*1000
        assert xt.min()>-.1 and xe.min()>-.1
        xt=np.maximum(0,xt);xe=np.maximum(0,xe)
        for masked in ([False,True] if c==1 else [False]):
            yt=np.maximum(0,yt0);ye=np.maximum(0,ye0)
            if masked:
                assert set(st)-set(rep.station_id)=={6590} and rep.station_id.nunique()==28
                for j,id_ in enumerate(st):
                    if id_==6590:continue
                    present=rep.loc[rep.station_id==id_,'valid_time'].to_numpy().astype('datetime64[D]')
                    yt[~np.isin(d,present),j]=np.nan
                    ye[~np.isin(dates,present),j]=np.nan
            u=np.array([np.quantile(v[np.isfinite(v)],.95,method='median_unbiased') if np.isfinite(v).any() else np.nan for v in yt.T])
            for rule,prefix in ([('report','direct_')] if masked else
                    ([('original','')] if c==1 else [('original',''),('report','direct_'),('drop29','drop29_')])):
                table=pd.read_csv(root/f'models/{prefix}thresholds.csv').query('lead==@h and country==@label and rule==@rule').sort_values('index')
                np.testing.assert_array_equal(table.station_id,st)
                np.testing.assert_allclose(table.q95_mm,u,atol=1e-12,rtol=0,equal_nan=True)
                np.testing.assert_array_equal(table.train_records,np.isfinite(yt).sum(0))
            it,jt=np.where(np.isfinite(yt))
            r=np.maximum(1.,u[jt])
            training=xt[it,jt]
            mean_total=training.mean(1).sum()
            obs_total=yt[it,jt].sum()
            factor=obs_total/mean_total
            # Retain the archived historical order and seeded priority convention.
            model=Analog.__new__(Analog)
            model.workers=1;model.cache={}
            model.trees={c:cKDTree(features(training,r,xday[it]),leafsize=32)}
            model.values={c:yt[it,jt]/r}
            model.priorities={c:np.random.default_rng(20261229+h+c).permutation(len(it))}
            ie,je=np.where(np.isfinite(ye)&np.isfinite(u[None,:]))
            desc=dict(lead=h,country=label,report=int(masked),stations=int(np.isfinite(u).sum()),
                      n_train=len(it),n_test=len(ie),sum_observed=obs_total,sum_forecast=mean_total,multiplier=factor)
            yield c,masked,desc,model,xe[ie,je],ye[ie,je],u[je],dayofyear(dates)[ie],ie

def run(job):
    root,h=job
    sys.path[:0]=[str(root),str(root/'package'),str(root/'regional')]
    from common import discrete
    from m2_replay import evaluate
    src=root/'package/inputs_local'
    selections=np.array(json.loads((src/f'results/step{h}_original_unrestricted_subsets.json').read_text()))
    assert selections.shape==(100,11)
    fits={'archived':np.array(json.loads((src/f'inputs/outputs/models/step{h}_m2_summary.json').read_text())['final_fit']['params'])}
    for rule,prefix in [('report','direct_'),('drop29','drop29_')]:
        fit=pd.read_csv(root/f'models/{prefix}fits.csv',float_precision='round_trip')
        row=fit.query("lead==@h and rule==@rule and model=='M2' and train_seed==0")
        assert len(row)==1 and row.converged.item()
        fits[rule]=row[[f'p{i}' for i in range(13)]].to_numpy()[0]
    panels=[];catalog=[];draws=[]
    for c,masked,desc,model,x,y,u,doy,day in prepare(root,h):
        catalog.append(desc)
        country=np.full(len(y),c)
        rules=['report'] if masked else ['archived'] if c==1 else list(fits)
        phase=2*np.pi*doy/365.25
        intercept={k:p[c]+p[5]*np.sin(phase)+p[6]*np.cos(phase) for k,p in fits.items() if k in rules}
        r=np.maximum(1.,u)
        def score(v):
            f,ad,b=discrete(v,y,u)
            scaled,_,s=discrete(desc['multiplier']*v,y,u)
            z=dict(raw=f,adj=ad,scale=scaled,ana=model.score(v,y,u,doy,country))
            z.update({k:evaluate(v,y,u,r,intercept[k],fits[k],True) for k in rules})
            if v.shape[1]==51:z.update(expected=(1/11-1/51)*b,scaled_exp=(1/11-1/51)*s)
            return z
        full=score(x)
        sums={k:np.zeros(len(x)) for k in full if k not in ['expected','scaled_exp']}
        for j,sel in enumerate(selections):
            out=score(x[:,sel])
            for k,val in out.items():sums[k]+=val/100
            for key in rules:
                draws.append(dict(lead=h,rule=key,country=desc['country'],draw=j,n=len(y),
                                  raw=out['raw'].sum(),csg=out[key].sum(),analog=out['ana'].sum(),scaled=out['scale'].sum()))
        def byday(a):return np.bincount(day,weights=a,minlength=730)
        for key in rules:
            col=dict(lead=h,rule=key,country=desc['country'],init=pd.date_range('2017-01-01',periods=730),n=byday(np.ones(len(x))).astype(int),
                     expected=byday(full['expected']),scaled_exp=byday(full['scaled_exp']))
            for label,a in [('f',full),('r',sums)]:
                for k in ['raw','adj','scale','ana',key]:col[('csg' if k==key else k)+'_'+label]=byday(a[k])
            panels.append(pd.DataFrame(col))
        print('Scored',desc,flush=True)
    return pd.concat(panels),pd.DataFrame(catalog),pd.DataFrame(draws)

if __name__=='__main__':
    r=Path(sys.argv[1]).resolve()
    out=Path(sys.argv[2]);out.mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        both=list(pool.map(run,[(r,24),(r,48)]))
    for name,frames in zip(['file_daily.csv.gz','training.csv','file_draws.csv.gz'],zip(*both)):
        pd.concat(frames).to_csv(out/name,index=False,float_format='%.16g')
