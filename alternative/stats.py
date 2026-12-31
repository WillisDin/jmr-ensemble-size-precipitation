"""Rebuild archived estimands from daily and verification-week × station totals."""
from pathlib import Path
import numpy as np
import pandas as pd


def weights(times, country, scheme):
    if scheme=='weather7':
        rng=np.random.default_rng(20261027)
        w=np.empty((5000,len(times)))
        periods=times.to_period('Q')
        for q in periods.unique():
            days=np.flatnonzero(periods==q)
            n=len(days)
            first=rng.integers(0,n,size=(5000,(n+6)//7,1))
            blocks=((first+np.arange(7))%n).reshape(len(w),-1)[:,:n]
            w[:,days]=np.array([np.bincount(row,minlength=n) for row in blocks])
        assert (w.sum(1)==len(times)).all()
        return w,None
    assert scheme=='week_site'
    rng=np.random.default_rng(20260817)
    n=len(times)
    w=np.zeros((5000,n))
    s=np.zeros((5000,len(country)))
    groups=[np.flatnonzero(country==c) for c in range(5)]
    for i in range(len(w)):
        w[i]=np.bincount(rng.integers(0,n,size=n),minlength=n)
        picked=np.concatenate([rng.choice(idx,len(idx),replace=True) for idx in groups])
        s[i]=np.bincount(picked,minlength=len(country))
    return w,s


def replicate_totals(frame,scheme):
    keys=['n','expected']+[x+str(j) for j in (51,11) for x in ('a50','a100','emp','adj','csg')]
    counts=frame[keys].sum()
    assert counts.n==84111
    if scheme=='weather7':
        init=pd.DatetimeIndex(frame.init)
        assert init.equals(pd.date_range('2017-01-01',periods=730))
        w,_=weights(init,None,scheme)
        totals=w@frame[keys].values
    else:
        country=frame[['station','file_index']].drop_duplicates().sort_values('station')
        assert len(country)==116
        weeks=pd.DatetimeIndex(sorted(frame.monday.unique()))
        w,s=weights(weeks,country.file_index.to_numpy(),scheme)
        totals=[]
        for key in keys:
            matrix=frame.pivot(index='monday',columns='station',values=key).fillna(0)
            np.testing.assert_array_equal(matrix.columns,country.station)
            np.testing.assert_array_equal(weeks,pd.DatetimeIndex(matrix.index))
            totals.append(((w@matrix.values)*s).sum(1))
        totals=np.column_stack(totals)
    t=pd.DataFrame(np.vstack((counts.values,totals)),columns=keys)
    return t.div(t.n,axis=0)


def estimate(t, code):
    f,s=t[code+'51'],t[code+'11']
    cost=s-f
    gap=t.csg11-t.csg51
    return dict(L51=f,L11=s,dL=cost,ratio=cost/t.expected,
                skill51=100*(1-f/t.emp51),skill11=100*(1-s/t.emp11),
                skill11_fixed=100*(1-s/t.emp51),
                skill_change_pp=100*(f/t.emp51-s/t.emp11),
                skill_change_fixed_pp=-100*cost/t.emp51,
                D51=f-t.adj51,D11=s-t.adj11,
                delta_D=cost-(t.adj11-t.adj51),
                full_minus_csg=f-t.csg51,loss_change_minus_csg=cost-gap)


def summarize(root, folder, write=False):
    root=Path(root)
    folder=Path(folder)
    daily=pd.read_csv(folder/'daily.csv')
    weekly=pd.read_csv(folder/'weekly.csv')
    draws=pd.read_csv(folder/'draws.csv')
    training=pd.read_csv(root/'training/results/daily.csv')
    reference=pd.read_csv(root/'package/tables/bootstrap.csv')
    ref=pd.read_csv(root/'training/results/summary.csv')
    rows=[]
    for h in (24,48):
        z=daily.query('lead==@h').reset_index(drop=True)
        original=training.query('lead==@h').reset_index(drop=True)
        assert (z.init==original.init).all() and (z.n==original.n).all()
        for key,other in zip(['csg51','csg11','emp51','emp11','expected'],
                             ['frozen51','frozen11','raw51','raw11','expected_emp']):
            np.testing.assert_allclose(z[key],original[other],rtol=1.e-9,atol=1.e-9)
        d=draws.query('lead==@h').reset_index(drop=True)
        np.testing.assert_array_equal(d.draw,np.arange(-1,100))
        np.testing.assert_array_equal(d.members,np.r_[51,np.full(100,11)])
        for key in ['a50','a100','emp','adj','csg']:
            np.testing.assert_allclose([z[key+'51'].sum()/84111,z[key+'11'].sum()/84111],
                                       [d[key][0],d[key][1:].mean()],rtol=1.e-11,atol=1.e-12)
        w=weekly.query('lead==@h').reset_index(drop=True)
        for col in z.columns[2:]:
            np.testing.assert_allclose(z[col].sum(),w[col].sum(),rtol=1.e-10)
        for scheme,frame in [('weather7',z),('week_site',w)]:
            t=replicate_totals(frame,scheme)
            for code in ['csg','a100','a50']:
                estimates=estimate(t,code)
                for name,values in estimates.items():
                    lo,hi=np.quantile(values.iloc[1:],[.025,.975])
                    rows.append(dict(lead=h,scheme=scheme,model=code,metric=name,
                                     estimate=values.iloc[0],lo=lo,hi=hi))
                    if code=='csg' and name=='D51':
                        ref_time,ref_sites=('quarter_7d','fixed') if scheme=='weather7' else ('calendar_week','within_country')
                        b=reference.query('lead==@h and time==@ref_time and stations==@ref_sites').iloc[0]
                        np.testing.assert_allclose([values.iloc[0],lo,hi],[b.delta_mm,b.low,b.high],rtol=0,atol=2.e-9)
                    if code=='csg' and scheme=='weather7' and name in ['ratio','skill_change_pp','skill_change_fixed_pp']:
                        field=dict(ratio='ratio',skill_change_pp='change_pp',skill_change_fixed_pp='change_fixed_pp')[name]
                        b=ref.query("lead==@h and training=='frozen'").iloc[0]
                        np.testing.assert_allclose([values.iloc[0],lo,hi],[b[field+s] for s in ('','_lo','_hi')],rtol=0,atol=1.e-8)
    result=pd.DataFrame(rows)
    if write:
        result.to_csv(folder/'summary.csv',index=False,float_format='%.12g',mode='x')
    else:
        stored=pd.read_csv(folder/'summary.csv')
        pd.testing.assert_frame_equal(result,stored,rtol=1.e-8,atol=1.e-10)
    print('Verified both leads, all 100 draws and the two paired resampling schemes.')
    print(result.query("model=='a100' and metric in ['dL','D51','ratio','skill_change_pp','skill_change_fixed_pp']").to_string(index=False))
