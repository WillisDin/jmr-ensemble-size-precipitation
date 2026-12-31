"""Neighboring rain conditional on the availability of a Belgian precipitation report.
Run with Python 3, NumPy, pandas and the station evidence + public RMI extracts:
    python -B belgium/neighbors.py . /new/output/path
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd


def source(root):
    sys.path.insert(0, str(root/'qc'))
    from record_mask import records
    rec = records(root/'qc/data').set_index(['timestamp','code']).sort_index()
    assert (rec.index.get_level_values('timestamp').hour == 0).all()
    assert rec.precip_quantity.min() == 0
    mask=pd.read_csv(root/'qc/tables/station_mask.csv').set_index('station_id')
    src = root/'package/inputs_local/evidence'
    with np.load(src/'official_reforecast_coordinates.npz') as cal:
        dates=cal['valid_time'].astype('datetime64[D]')
    with np.load(src/'belgium_steps24_48.npz') as b:
        sel=b['station_id']!=6590
        ids=b['station_id'][sel]
        assert len(ids)==28 and set(ids)==set(rec.index.get_level_values('code'))
        lat,lon=[np.deg2rad(b['station_'+k][sel]) for k in ('latitude','longitude')]
        a=np.sin((lat[:,None]-lat)/2)**2+np.cos(lat[:,None])*np.cos(lat)*np.sin((lon[:,None]-lon)/2)**2
        km=12742*np.arcsin(np.sqrt(a))
        assert np.all(np.sort(km)[:,1]>0)
        initial=b['forecast_time_ns'].astype('datetime64[ns]').astype('datetime64[D]')
        hist,test=[],[]
        for k,h in enumerate((24,48)):
            tm=dates[:,:,k]
            keep=(tm>=np.datetime64('1997-01-01'))&(tm<np.datetime64('2017-01-01'))
            hist.append(pd.DataFrame(b['reforecast_obs_tp_m'][:,:,k,:][keep][:,sel]*1000.,
                                     columns=ids,index=pd.to_datetime(tm[keep])))
            test.append(pd.DataFrame(b['forecast_obs_tp_m'][:,k,:][:,sel]*1000.,
                                     columns=ids,index=pd.to_datetime(initial+np.timedelta64(k+1,'D'))))
    series=pd.DataFrame(dict(id=ids))
    for r in (1,2):
        pos=np.argsort(km,axis=1)[:,r]
        series[f'id{r}']=ids[pos]
        series[f'km{r}']=km[np.arange(len(ids)),pos]
    def combine(parts):
        frame=pd.concat(parts)
        assert frame.notna().all().all()
        dup=frame.loc[frame.index.duplicated(keep=False)]
        assert (dup.groupby(level=0).nunique()==1).all().all()
        return frame[~frame.index.duplicated()].sort_index()
    def flags(frame):
        idx=pd.MultiIndex.from_product([frame.index,ids],names=['timestamp','code'])
        x=rec.reindex(idx).reset_index()
        x['absent']=~idx.isin(rec.index)
        x['missing']=x.precip_quantity.isna()
        x['eupp']=frame.to_numpy().ravel()
        x['pre']=x.timestamp<pd.to_datetime(x.code.map(mask.mask_end_exclusive))
        return x
    qc=[]
    panels={}
    for sample,parts in [('train',hist),('verify',test)]:
        for tag,frame in zip(['24','48','union'],parts+[combine(parts)]):
            x=flags(frame)
            qc.append(dict(sample=sample,lead=tag,days=len(frame),station_days=len(x),
                           missing=x.missing.sum(),archived_zero_if_missing=(x.missing&(x.eupp==0)).sum(),
                           before_start=x.pre.sum(),absent=x.absent.sum(),blank=(~x.absent&x.missing).sum()))
            if tag=='union':panels[sample]=x
    ctrl=pd.DataFrame(qc)
    assert ctrl.missing.values[[0,1,3,4,5]].tolist()==[30808,30928,1739,1744,1745]
    assert ctrl.archived_zero_if_missing.values[[0,1,3,4,5]].tolist()==[30808,30926,1739,1744,1745]
    return series,ctrl,panels


def evaluate(x,series,period,rank,strict=False):
    x=x.copy()
    z=x.set_index(['timestamp','code'])
    partner=x.code.map(series.set_index('id')[f'id{rank}'])
    nbr=z.reindex(pd.MultiIndex.from_arrays([x.timestamp,partner]))
    x['amount']=nbr.precip_quantity.to_numpy()
    x['duration']=nbr.precip_range.to_numpy()
    x['km']=x.code.map(series.set_index('id')[f'km{rank}'])
    x['ym']=x.timestamp.dt.to_period('M')
    if strict:
        x=x[(x.duration==1)&(x.missing|(x.precip_range==1))].copy()
    x=x[x.amount.notna()].copy()
    x['wet']=(x.amount>0).astype(int)
    x['wet1']=(x.amount>=1).astype(int)
    groups=dict(missing=x.missing,zero=x.precip_quantity==0,positive=x.precip_quantity>0,
                reported=~x.missing,pre=x.pre&x.missing,
                missing_eupp0=x.missing&(x.eupp==0),zero_eupp0=(x.precip_quantity==0)&(x.eupp==0),absent_later=~x.pre&x.absent,
                blank_later=~x.pre&x.missing&~x.absent)
    label=dict(period=period,neighbor=rank,code1=int(strict))
    out=[]
    tables={}
    for g,cond in groups.items():
        a=x[cond]
        if not len(a): continue
        out.append(dict(**label,group=g,n=len(a),sites=a.code.nunique(),
                        wet=a.wet.sum(),wet_rate=a.wet.mean(),ge1_rate=a.wet1.mean(),
                        median_distance=a.km.median()))
        tables[g]=a.groupby(['code','ym']).agg(n=('wet','size'),rain=('wet','mean'),ge1=('wet1','mean'))
    contrasts=[]
    for g in ['missing','absent_later','blank_later','missing_eupp0']:
        if g not in tables:continue
        key='zero_eupp0' if g=='missing_eupp0' else 'zero'
        cell=tables[g].join(tables[key].add_prefix('z_'),how='inner')
        if not len(cell):continue
        cell=cell.join(tables['reported'].add_prefix('all_'))
        cell=cell.join(tables['positive'].add_prefix('p_'))
        cell['diff']=cell.rain-cell.z_rain
        for positive in (False,True):
            cc=cell.dropna() if positive else cell
            if len(cc)==0:continue
            def avg(col):
                return np.average(cc[col],weights=cc.n)
            def jack(axis):
                temp=pd.DataFrame(dict(num=cc['diff']*cc.n,den=cc.n)).groupby(level=axis).sum()
                if len(temp)<2:return np.nan,np.nan
                j=(temp.num.sum()-temp.num)/(temp.den.sum()-temp.den)
                return j.min(),j.max()
            low,high=jack('code')
            lo_m,hi_m=jack('ym')
            contrasts.append(dict(**label,group=g,require_positive=int(positive),
                                 n=cc.n.sum(),n_zero=cc.z_n.sum(),sites=cc.index.get_level_values('code').nunique(),
                                 site_months=len(cc),missing_rate=avg('rain'),zero_rate=avg('z_rain'),
                                 reported_rate=avg('all_rain'),positive_rate=avg('p_rain') if positive else np.nan,
                                 difference=avg('diff'),diff_ge1=avg('ge1')-avg('z_ge1'),
                                 omit_site_min=low,omit_site_max=high,omit_month_min=lo_m,omit_month_max=hi_m))
    return out,contrasts


if __name__=='__main__':
    root,dest=map(lambda s:Path(s).resolve(),sys.argv[1:])
    series,ctrl,panels=source(root)
    print(ctrl.to_string(index=False))
    rates,contrasts=[],[]
    panels['early']=panels['train'][panels['train'].timestamp.dt.year<=2002]
    panels['later']=panels['train'][panels['train'].timestamp.dt.year>=2003]
    for period,x in panels.items():
        for rank in (1,2):
            for strict in ([False,True] if period=='later' else [False]):
                y,p=evaluate(x,series,period,rank,strict)
                rates.extend(y)
                contrasts.extend(p)
    rates=pd.DataFrame(rates)
    contrasts=pd.DataFrame(contrasts)
    dest.mkdir(parents=True,exist_ok=False)
    for name,table in [('distances',series),('control',ctrl),('raw',rates),('matched',contrasts)]:
        table.to_csv(dest/f'{name}.csv',index=False,float_format='%.10g')
    print(rates.query("neighbor==1 and code1==0").round(4).to_string(index=False))
    print(contrasts.query("require_positive==0").round(4).to_string(index=False))
