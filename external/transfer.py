"""Non-overlapping year and two-archive check. Run from external/ after ingest.py."""
import pandas as pd, numpy as np, json, sys
from pathlib import Path
sys.path.insert(0,'../package')
from m2_replay import evaluate
root=Path('../package/inputs_local')
arch=np.load(root/'evidence/netherlands_steps24_48.npz')
uall=pd.read_csv('../models/thresholds.csv')
st=arch['station_id']
def params(h,rule):
    if rule=='frozen':
        fit=json.loads((root/f'inputs/outputs/models/step{h}_m2_summary.json').read_text())
        return np.array(fit['final_fit']['params'])
    tab=pd.read_csv('../models/'+('direct_' if rule=='report' else 'rmi_')+'fits.csv')
    r=tab[(tab.rule==rule)&(tab.lead==h)&(tab.model=='M2')&(tab.train_seed==0)]
    assert len(r)==1
    return r[[f'p{i}' for i in range(13)]].values.ravel()
def threshold(h):
    x=uall[(uall.lead==h)&(uall.country=='netherlands')]
    u=x[x.rule=='original'].set_index('station_id').loc[st].q95_mm.to_numpy()
    for rule in x.rule.unique():
        assert np.allclose(u,x[x.rule==rule].set_index('station_id').loc[st].q95_mm,equal_nan=True)
    return u
def weights(dt):
    g=np.random.default_rng(20261027); w=np.zeros((5000,len(dt)))
    for quarter in dt.to_period('Q').unique():
        idx=np.where(dt.to_period('Q')==quarter)[0];n=len(idx)
        sel=(g.integers(0,n,(len(w),-(-n//7),1))+np.arange(7))%n
        w[:,idx]=np.array([np.bincount(x,minlength=n) for x in sel.reshape(len(w),-1)[:,:n]])
    return w
def raw(x,y,u):
    a=np.sort(np.maximum(0,x-u[:,None]),axis=1);m=a.shape[1]
    loss=np.mean(abs(a-np.maximum(0,y-u)[:,None]),axis=1)
    pairs=a@(2*np.arange(m)+1-m)
    return np.array([loss-pairs/(m*(m-1)),loss-pairs/m**2])
rng=np.random.default_rng(20261229)
draws=np.stack([rng.choice(50,size=11,replace=False) for i in range(100)])
summary=[];qc=[];repl=[];bridge=[]
def score(name,h,dt,X,Y,rule='frozen',mode='plan'):
    u=threshold(h)
    assert X.shape==(len(dt),len(st),50)
    candidate=np.isfinite(u+Y)&np.isfinite(X).all(2)
    valid=candidate&((X.min(2)>-.1)|(mode=='clip_all'))
    i,j=np.where(valid);x=np.maximum(0,X[i,j]);y=np.maximum(0,Y[i,j]);t=u[j]
    if mode=='trace05':x[x<.05]=0
    p=params(h,rule)
    phase=np.array([d.timetuple().tm_yday for d in dt+pd.Timedelta(hours=h)])[i]*2*np.pi/365.25
    b=p[4]+p[5]*np.sin(phase)+p[6]*np.cos(phase)
    key=dict(archive=name,lead=h,fit=rule,mode=mode)
    qc.append(dict(**key,stations=len(np.unique(j)),total=int(np.isfinite(u).sum())*len(dt),obs_valid=int(np.isfinite(u+Y).sum()),days=len(np.unique(i)),eligible=candidate.sum(),dropped=(candidate&~valid).sum(),minimum_mm=X[candidate].min(),neg_members=(X[candidate]<0).sum(),zero_frac=(x==0).mean(),mean_fc=x.mean(),mean_obs=y.mean(),exceed=(y>t).sum()))
    def one(a):
        l=evaluate(a,y,t,np.maximum(t,1),b,p,True);r=raw(a,y,t)
        return np.array([l,*r,l-r[0],l-r[1]])
    f=one(x);s=np.zeros_like(f)
    rep=[]
    for k,draw in enumerate(draws):
        a=one(x[:,draw]);s+=a/len(draws)
        rep.append(a.mean(1))
        repl.append(dict(**key,draw=k,**dict(zip(('loss','adjusted','empirical','D_adjusted','D_empirical'),rep[-1]))))
    rep=np.array(rep)
    w=weights(dt)
    den=w@np.bincount(i,minlength=len(dt))
    assert den.min()>0
    def ci(a):
        return np.quantile((w@np.bincount(i,weights=a,minlength=len(dt)))/den,[.025,.975])
    for k,label in enumerate(['CSG','RAWadj','RAWemp','Dadj','Demp']):
        lo,hi=ci(s[k]-f[k]);dl,dh=ci(f[k]);sl,sh=ci(s[k])
        summary.append(dict(**key,metric=label,n=len(y),full=f[k].mean(),full_low=dl,full_high=dh,reduced=s[k].mean(),reduced_low=sl,reduced_high=sh,change=(s[k]-f[k]).mean(),low=lo,high=hi,mcse=rep[:,k].std(ddof=1)/10,reverse=(rep[:,k]*f[k].mean()<0).sum() if k>=3 else ''))
    print(name,h,rule,mode,len(y),summary[-2]['full'],summary[-2]['change'],flush=True)
def bridge_scores(h,x0,y0):
    i0=np.array([pd.Timestamp(2018,m,d).timetuple().tm_yday-1 for m in range(1,13) for d in (1,15)])
    dt=pd.date_range('2018-01-01',periods=365)[i0]
    def get(day,k):
        with np.load(f'fields/{day.date()}_{k}.npz') as f:
            ii=np.argmin(abs(f['lat'][:,None]-arch['station_latitude']),axis=0)
            jj=np.argmin(abs(f['lon'][:,None]-arch['station_longitude']),axis=0)
            return f['v'][:,ii,jj].T.astype(float)*1000
    a=np.array([get(d,h)-get(d,h-6) for d in dt])
    b=x0[365+i0];o=y0[365+i0];q=transfer['obs_2018'][i0,:,h//24-1]
    keep=np.isfinite(threshold(h)+o+q)&(a.min(2)>-.1)&(b.min(2)>-.1)
    x,z=[np.maximum(0,r[keep]) for r in [a,b]]
    row=dict(lead=h,n=len(x),stations=keep.any(0).sum(),n_dates=len(dt),obs_mae=abs(o-q)[keep].mean(),member_mae=abs(x-z).mean(),member_corr=np.corrcoef(x.ravel(),z.ravel())[0,1],avg_mae=abs(x.mean(1)-z.mean(1)).mean(),avg_corr=np.corrcoef(x.mean(1),z.mean(1))[0,1],zero_wb=(x==0).mean(),zero_eu=(z==0).mean())
    bridge.append(row)
if __name__=='__main__':
    first='baseline' in sys.argv
    if not first:
        transfer=np.load('stations.npz')
        assert np.array_equal(st,transfer['station_id'])
    for k,h in enumerate([24,48]):
        dt=pd.date_range('2017-01-01',periods=730)
        a=arch['forecast_tp_m'][:,1:,:,k].transpose(2,0,1).astype(float)*1000
        y=arch['forecast_obs_tp_m'][:,k,:].astype(float)*1000
        for year in [2017,2018]:
            sel=dt.year==year
            score('EU'+str(year),h,dt[sel],a[sel],y[sel])
        for mode in ['plan','trace05']:
            score('EU1718',h,dt,a,y,mode=mode)
        if first:continue
        bridge_scores(h,a,y)
        dt=pd.DatetimeIndex(transfer['init'])
        x=np.diff(transfer['tp_m'].astype(float)[:,:,:,2*k:2*k+2],axis=-1)[...,0]*1000
        obs=transfer['y_mm'][:,:,k]
        for m in ['plan','trace05','clip_all']:score('WB2021',h,dt,x,obs,mode=m)
        for rule in ('rmi','report'):
            score('WB2021',h,dt,x,obs,rule=rule)
        alt=x.copy()
        if Path('north_280.npz').is_file():
            with np.load('north_280.npz') as f:
                assert f['latitude']==53.25 and f['longitude']==6.50
                np.testing.assert_array_equal(f['member'],np.arange(1,51))
                np.testing.assert_array_equal(f['init'],dt.values)
                np.testing.assert_array_equal(f['leads'],[18,24,42,48])
                north_slabs=f['tp_m']
            assert north_slabs.shape==(365,50,4) and np.isfinite(north_slabs).all()
        else:
            north_slabs=None
        for i,d in enumerate(dt):
            def north(l):
                if north_slabs is not None:
                    return north_slabs[i,:,[18,24,42,48].index(l)].astype(float)
                with np.load(f'fields/{d.date()}_{l}.npz') as f:
                    return f['v'][:,np.where(f['lat']==53.25)[0][0],np.where(f['lon']==6.5)[0][0]].astype(float)
            alt[i,st==280,:]=(north(h)-north(h-6))*1000
        score('WB2021',h,dt,alt,obs,mode='northern_tie')
    for tab,name in zip([summary,qc,repl,bridge],['scores','qc','draw_stats','bridge']):
        pd.DataFrame(tab).to_csv(('early_' if first else '')+name+'.csv',index=False)
    np.savetxt('subsets_1based.csv',draws+1,fmt='%d',delimiter=',')
