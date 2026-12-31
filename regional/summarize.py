"""Paired inference on score contributions. No raw forecasts or precipitation observations required."""
from pathlib import Path
import os,sys
for k in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from common import *
from extract import DATES
def stats(mat,labels):
    a=dict(all_metrics(mat,labels))
    for key,m in a.items():
        m['relative_pct']=100*m['delta']/m['L_full']
        m['delta_minus_csg']=m['delta']-a['CSG']['delta']
        m['full_minus_csg']=m['L_full']-a['CSG']['L_full']
        m['reduced_minus_csg']=m['L_11']-a['CSG']['L_11']
        m['advantage_vs50']=m['L_11']-m['raw_full']
    return a

def mat_sites(sub,nt,cols,w):
    """Independent station resampling by source group, crossed with date weights."""
    g=np.random.default_rng(61841)
    station=sub[['station','group']].drop_duplicates().sort_values('station')
    assert station.station.is_unique
    I=nt.get_indexer(sub.init)
    J=pd.Index(station.station).get_indexer(sub.station)
    assert min(I.min(),J.min())>=0
    ns=len(station);st=np.zeros((5001,ns));st[0]=1.
    for group in GROUPS:
        ids=np.flatnonzero((station.group==group).to_numpy())
        if len(ids):st[1:,ids]=g.multinomial(len(ids),np.ones(len(ids))/len(ids),size=5000)
    assert (st.sum(1)==ns).all()
    out=np.empty((len(st),len(cols)))
    for j,name in enumerate(cols):
        m=np.zeros((len(nt),ns));m[I,J]=sub[name]
        out[:,j]=((w@m)*st).sum(1)
    return out

def analyse(df,lead,dates=DATES):
    assert not df.duplicated(['station','init']).any()
    labels=list(df.columns)[5:]
    assert labels[0]=='n' and df.n.eq(1).all() and df.lead.eq(lead).all()
    R=[];leave=[]
    original=df.group!='newDE';extra=df.group=='newDE'
    primary=df.init.dt.year!=2021
    groups={'extra_years':primary,'extra_new':primary&extra,
            'extra_old':primary&original,'extra_NL':primary&(df.group=='NL'),
            'extra_DE':primary&(df.group=='DE'),'extra_allDE':primary&(df.group!='NL'),
            'extra_auto':primary&(df.auto==1),
            'all_years':df.n==1,'all_new':extra,
            **{str(y):df.init.dt.year==y for y in range(2019,2023)}}
    for yr in (2019,2020,2021,2022):
        for part in GROUPS:groups[str(yr)+'_'+part]=(df.init.dt.year==yr)&(df.group==part)
    for tag,which in groups.items():
        selected=df[which]
        dt=dates if tag.startswith('all_') else dates[dates.year!=2021] if tag.startswith('extra') else dates[dates.year==int(tag[:4])]
        d=selected.groupby('init')[labels].sum().reindex(dt,fill_value=0).values
        assert d[:,0].sum()==len(selected)>0
        for length in ([4,2,7] if tag in ('extra_years','extra_new','all_years','all_new') else [4]):
            w=day_weights(dt,length)
            for sampling in (['dates','dates_sites'] if tag in ('extra_years','extra_new','all_years','all_new') and length==4 else ['dates']):
                mat=w@d if sampling=='dates' else mat_sites(selected,dt,labels,w)
                np.testing.assert_allclose(mat[0],d.sum(0),rtol=2e-13,atol=1.e-9)
                for label,m in stats(mat,labels).items():
                    R.append(dict(lead=lead,sample=tag,method=label,block=length,scheme=sampling,n=len(selected),runs=len(dt),stations=selected.station.nunique(),**quantile(m)))
        if tag in ('extra_years','extra_new','all_years','all_new'):
            for label,m in stats(d.sum(0)-d,labels).items():
                for k in ('delta','ratio','skill_pp','fixed_pp','D'):
                    v=m[k]
                    leave.append(dict(lead=lead,sample=tag,method=label,metric=k,low=v.min(),high=v.max(),omit_low=dt[v.argmin()].date(),omit_high=dt[v.argmax()].date(),negative=(v<0).sum(),zero=(v==0).sum(),positive=(v>0).sum()))
    return R,leave

def run(source,out,dates=DATES):
    a=[];b=[]
    for lead in (24,48):
        q=pd.read_csv(source/f'case{lead}.csv.gz',parse_dates=['init'])
        r,v=analyse(q,lead,dates);a+=r;b+=v
    out.mkdir(parents=True,exist_ok=False)
    save(pd.DataFrame(a),out/'summary.csv');save(pd.DataFrame(b),out/'leave_one.csv')
    print('Summarized',len(a),'contrasts and',len(b),'single-initialization ranges.')
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
