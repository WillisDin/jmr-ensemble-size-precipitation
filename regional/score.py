"""Score identically paired, temporally held-out station records. Source values are not distributed in the numerical edition."""
import os,sys
for k in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from common import *
from extract import HOURS,DATES,BRIDGE,sites

def inputfile(folder,source,private):
    direct=folder/source
    return direct if direct.is_file() else folder/private/source

def inputs(root,stored,source):
    tab=sites(root)
    with np.load(stored/'cumulative.npz') as z:
        assert np.array_equal(z['hours'],HOURS) and np.array_equal(z['station'],tab.station_id)
        assert np.array_equal(z['country'],tab.country)
        dt=pd.DatetimeIndex(z['init']); assert dt.equals(BRIDGE.append(DATES).as_unit(dt.unit))
        tp=z['tp_m'].astype(float)
    ids=tab[tab.country==4].station_id.to_numpy()
    codes=tab[tab.country==3].station_id.to_numpy()
    nm=pd.read_csv(inputfile(source/'knmi','observations.csv.gz','private'),parse_dates=['date'],converters={'y_mm':lambda x:float(x) if x else np.nan}).pivot(index='date',columns='station_id',values='y_mm').loc[:,ids]
    with np.load(inputfile(source/'dwd','obs.npz','local')) as z:
        assert np.array_equal(codes,z['station_id'])
        german,auto=[pd.DataFrame(z[k],index=pd.DatetimeIndex(z['dates']),columns=codes) for k in ['y_mm','y_auto_mm']]
    dates=nm.index
    assert len(dates)==1462
    obs=np.column_stack((nm.to_numpy(),german.loc[dates].to_numpy()))
    checked=np.column_stack((nm.to_numpy(),auto.loc[dates].to_numpy()))
    assert np.allclose(obs[np.isfinite(checked)],checked[np.isfinite(checked)]) and np.nanmin(obs)>=0
    assert tp.shape==(len(dt),126,50,4) and np.isfinite(tp).all()
    return tab,tp,obs,checked,dates

def bridge(root,tab,tp,source):
    rows=[]
    aux=root/'package/inputs_local/evidence'
    with np.load(inputfile(source/'dwd','obs.npz','local')) as z:
        de=pd.DataFrame(z['y_mm'],index=pd.DatetimeIndex(z['dates']),columns=z['station_id'])
    for country,label,group in [(4,'netherlands','NL'),(3,'germany','DE')]:
        subset=tab[tab.group==group]
        idx=subset.index.to_numpy()
        with np.load(aux/f'{label}_steps24_48.npz') as n:
            cols=pd.Index(n['station_id']).get_indexer(subset.station_id)
            assert (cols>=0).all()
            np.testing.assert_allclose(n['station_latitude'][cols],subset.lat,atol=1e-7)
            np.testing.assert_allclose(n['station_longitude'][cols],subset.lon,atol=1e-7)
            for k,h in enumerate((24,48)):
                ix=(BRIDGE-pd.Timestamp('2017-01-01')).days
                old=n['forecast_tp_m'][cols,1:,:,k].transpose(2,0,1)[ix].astype(float)*1000
                ori=n['forecast_obs_tp_m'][:,k,:][ix][:,cols].astype(float)*1000
                now=(tp[:len(BRIDGE),:,:,2*k+1][:,idx]-tp[:len(BRIDGE),:,:,2*k][:,idx])*1000
                with np.load(root/'external/stations.npz') as dutch:
                    if label=='netherlands':
                        aligned=dutch['obs_2018'][ix-365,:,k][:,cols]
                        both=(DATES.year==2021)
                        ii=(DATES[both]-pd.Timestamp('2021-01-01')).days
                        np.testing.assert_array_equal(tp[len(BRIDGE):][both][:,idx],dutch['tp_m'][ii][:,cols])
                    else:
                        aligned=de.loc[BRIDGE+pd.Timedelta(hours=h),subset.station_id].to_numpy()
                keep=np.isfinite(ori+aligned)&(old.min(2)>-.1)&(now.min(2)>-.1)
                a,b=[np.maximum(v[keep],0.) for v in (old,now)]
                rows.append(dict(group=group,lead=h,n=keep.sum(),stations=keep.any(0).sum(),obs_mae=abs(ori-aligned)[keep].mean(),member_mae=abs(a-b).mean(),member_corr=np.corrcoef(a.ravel(),b.ravel())[0,1],mean_mae=abs(a.mean(1)-b.mean(1)).mean(),mean_corr=np.corrcoef(a.mean(1),b.mean(1))[0,1]))
    return pd.DataFrame(rows)

def fit(root,h,x,y,u,doy,c,selections,workers,groups):
    sys.path[:0]=[str(root/'package'),str(Path(__file__).resolve().parents[1])]
    from m2_replay import evaluate
    from alternative.analog import Analog
    f=gain_data(root,h)
    res,ss=simple(x,y,u,f.scale.values,c,selections)
    par=np.array(json.loads((root/f'package/inputs_local/inputs/outputs/models/step{h}_m2_summary.json').read_text())['final_fit']['params'])
    phase=2*np.pi*doy/365.25
    b=par[c]+par[5]*np.sin(phase)+par[6]*np.cos(phase)
    model=Analog(root,h,workers=workers)
    def predict(v):return evaluate(v,y,u,np.maximum(1.,u),b,par,True),model.score(v,y,u,doy,c)
    res['csg_f'],res['ana_f']=predict(x)
    res['csg_r']=np.zeros(len(y));res['ana_r']=np.zeros(len(y))
    draw=[];bygroup=[]
    for i,sel in enumerate(selections):
        cr,an=predict(x[:,sel])
        res['csg_r']+=cr/len(selections);res['ana_r']+=an/len(selections)
        draw.append(dict(lead=h,draw=i,raw11=ss[i,1],adjusted11=ss[i,2],scaled11=ss[i,3],csg11=cr.mean(),ana11=an.mean()))
        raw=discrete(x[:,sel],y,u)[0]
        scaled=discrete(x[:,sel]*f.scale.values[c][:,None],y,u)[0]
        for label,mask in groups.items():
            bygroup.append(dict(lead=h,draw=i,sample=label,n=int(mask.sum()),raw=raw[mask].mean(),csg=cr[mask].mean(),analog=an[mask].mean(),scaled=scaled[mask].mean()))
        if i%25==24:print(h,i+1,'draws complete',flush=True)
    return res,pd.DataFrame(draw),pd.DataFrame(bygroup)

def score(root,stored,source,dst,workers=1):
    t,x,o,auto,valid=inputs(root,stored,source)
    paired=bridge(root,t,x,source)
    print(paired.to_string(index=False),flush=True)
    dst.mkdir(parents=True,exist_ok=False)
    save(paired,dst/'bridge.csv')
    sel=np.loadtxt(root/'external/reference/subsets_1based.csv',delimiter=',',dtype=int)-1
    rng=np.random.default_rng(20261229)
    assert np.array_equal(sel,np.stack([rng.choice(50,size=11,replace=False) for i in range(100)]))
    draws=[];scores=[];qc=[];by=[]
    for k,h in enumerate((24,48)):
        fc=(x[len(BRIDGE):,:,:,2*k+1]-x[len(BRIDGE):,:,:,2*k])*1000.
        end=DATES+pd.Timedelta(hours=h)
        ix=valid.get_indexer(end);assert ix.min()>=0
        y=o[ix];check=np.isfinite(auto[ix])
        use=np.isfinite(y)&(fc.min(2)>-.1)
        i,j=np.where(use)
        country=t.country.to_numpy()[j].astype(int)
        u=t[f'q95_{h}'].to_numpy()[j]
        year=end.year
        doy=(end-pd.to_datetime(year.astype(str)+'-01-01')).days.to_numpy()+1
        cases=np.maximum(0,fc[i,j])
        for group in GROUPS:
            for yr in sorted(set(DATES.year)):
                mask=(DATES.year.to_numpy()==yr)[:,None]&(t.group.to_numpy()==group)
                ok=mask&use
                qc.append(dict(group=group,lead=h,year=yr,total=mask.sum(),runs=(DATES.year==yr).sum(),n=ok.sum(),report=np.isfinite(y[mask]).sum(),auto=(ok&check).sum(),minimum_mm=fc[mask].min(),negative=(fc[mask]<0).sum(),stations=ok.any(0).sum(),grids=t.loc[ok.any(0),['cell_lat','cell_lon']].drop_duplicates().shape[0],exceed=(y[ok]>np.broadcast_to(t[f'q95_{h}'].to_numpy(),y.shape)[ok]+1.e-9).sum()))
        first=(DATES.year.to_numpy()[i]!=2021)
        groups={'extra_years':first,'extra_new':first&(t.group.to_numpy()[j]=='newDE')}
        res,d,g=fit(root,h,cases,y[i,j],u,doy[i],country,sel,workers,groups)
        by.append(g)
        z=pd.DataFrame(dict(lead=h,init=DATES[i],group=t.group.to_numpy()[j],station=j,auto=check[i,j].astype(int),**res))
        assert len(z)==use.sum() and z.notna().all().all()
        draws.append(d);scores.append(z)
        save(z,dst/f'case{h}.csv.gz')
    save(pd.DataFrame(qc),dst/'qc.csv')
    save(pd.concat(draws),dst/'draws.csv')
    save(pd.concat(by),dst/'subgroup_draws.csv')
if __name__=='__main__':
    score(*[Path(p).resolve() for p in sys.argv[1:5]],workers=int(sys.argv[5]) if len(sys.argv)>5 else 1)
