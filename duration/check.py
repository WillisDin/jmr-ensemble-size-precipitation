"""Verify archived fits, scores and deletion results. No station stores required."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd


def close(a,b,tol=1e-11):
    np.testing.assert_allclose(a,b,rtol=0,atol=tol)


def verify(root=Path('.'),here=Path(__file__).resolve().parent):
    root=Path(root)
    def data(file):
        return pd.read_csv(Path(here)/'results'/(file+'.csv'))
    fit,cv,q=map(data,('final','validation','thresholds'))
    dates,windows,loo=map(data,('daily','windows','leave_one_out'))
    scores,draws=map(data,('transfer','draws'))
    assert len(fit)==2 and len(cv)==40 and len(q)==232
    assert len(dates)==1460 and len(windows)==12 and len(loo)==10
    assert len(scores)==6 and len(draws)==600
    assert cv.converged.all() and fit.converged.all()
    assert np.isfinite(pd.concat([cv,fit])[[f'p{i}' for i in range(13)]]).all().all()
    ref=pd.read_csv(root/'events/results/dutch_dates_per_lead.csv')
    r0=pd.read_csv(root/'window/groups.csv').set_index('group')
    def ref_transfer(name):
        r=pd.read_csv(root/f'external/reference/{name}.csv')
        return r[(r.archive=='EU1718')&(r['mode']=='plan')&(r.fit=='frozen')]
    r1,r2=map(ref_transfer,('scores','draw_stats'))
    for h in (24,48):
        z=fit[fit.lead==h].iloc[0]
        a=cv[cv.lead==h]
        penalty=a.groupby('penalty').valid_scaled_crps.mean()
        assert sorted(penalty.index)==[0,.01,.1,1]
        assert (a.groupby(['penalty','fold']).size()==1).sum()==20
        assert set(a.fold)==set(range(1,6))
        assert z.penalty==max(penalty[penalty<=1.001*penalty.min()].index)
        assert (a.n_valid+a.n_train==z.n_train).all()
        b=q[q.lead==h]
        assert len(b)==b.station_id.nunique()==116 and (b.q12_mm>0).all()
        assert b.n.sum()==z.n_train=={24:461532,48:461516}[h]
        d=dates[dates.lead==h].set_index('date').sort_index()
        refd=ref[ref.lead==h].set_index('date').sort_index()
        assert d.index.equals(refd.index) and d.index.nunique()==730
        assert (d.n==refd.n).all()
        for field in ('obs','ens'):
            close(d[field+'_total_mm'],d[field+'_prev_mm']+d[field+'_last_mm'])
            for new,old in [('prev','prev'),('last','target')]:
                close(d[field+'_'+new+'_mm'],refd[field+'_'+old],1e-9)
        close(d.D_last_mm,refd.delta_mm,1e-7)
        wet=(d.ens_total_mm>=3)&(d.obs_total_mm>=3)
        assert (wet==d.selected).all() and wet.sum()=={24:55,48:54}[h]
        aug=d.index=='2018-08-10'
        masks=dict(all=d.n>0,all_no_Aug10=~aug,selected=wet,selected_no_Aug10=wet&~aug,
                   Aug10=aug,Jan13=d.index=='2017-01-13')
        w=windows[windows.lead==h].set_index('group')
        keys=['last','total']+(['prev'] if h==48 else [])
        for key in keys:
            close(d['D_'+key+'_mm'],d['L_'+key+'_mm']-d['R_'+key+'_mm'])
        for group,mask in masks.items():
            sel=d[mask]
            row=w.loc[group]
            assert row.dates==len(sel) and row.n==sel.n.sum()
            for field in d.columns.drop(['n','lead','selected']):
                close(row[field],np.average(sel[field],weights=sel.n))
            if group in ['all','selected']:
                if h==48:
                    close([row.D_prev_mm,row.D_last_mm],r0.loc[group,['D42_mm','D48_mm']])
                for key in keys:
                    l=loo[(loo.lead==h)&(loo.group==group)&(loo.window==key)].iloc[0]
                    D=row['D_'+key+'_mm']
                    left=(D*row.n-sel.n*sel['D_'+key+'_mm'])/(row.n-sel.n)
                    close([l.D_mm,l.minimum_mm,l.maximum_mm],[D,left.min(),left.max()])
                    assert l.dates==len(left) and l.sign_changes==(left*D<0).sum()
                    assert l.omit_min==left.idxmin() and l.omit_max==left.idxmax()
        t=scores[scores.lead==h].set_index('group')
        subset={}
        for group,row in t.iterrows():
            g=draws[(draws.lead==h)&(draws.group==group)].sort_values('draw')
            assert list(g.draw)==list(range(100))
            subset[group]=g[['L11_mm','R11_mm','D11_mm']].to_numpy()
            close(g.D11_mm,g.L11_mm-g.R11_mm)
            close(subset[group].mean(0),[row.L11_mm,row.R11_mm,row.D11_mm])
            close([row.D50_mm,row.delta_L_mm,row.delta_D_mm,row.fixed_raw_D11_mm],
                  [row.L50_mm-row.R50_mm,row.L11_mm-row.L50_mm,row.D11_mm-row.D50_mm,row.L11_mm-row.R50_mm])
            assert row.reversals==(g.D11_mm*row.D50_mm<0).sum()
            assert row.n==w.loc[group,'n'] and row.dates==w.loc[group,'dates']
        close(subset['all'],r2[r2.lead==h].sort_values('draw')[['loss','adjusted','D_adjusted']])
        cols=[k for k in t.columns if k.endswith('_mm')]
        for values in (subset,{k:t.loc[k,cols].to_numpy() for k in t.index}):
            a,b,c=['all','Aug10','all_no_Aug10']
            close(values[a],(values[b]*t.loc[b,'n']+values[c]*t.loc[c,'n'])/t.loc[a,'n'])
        for key,metric in [('L','CSG'),('R','RAWadj'),('D','Dadj')]:
            m=r1[(r1.lead==h)&(r1.metric==metric)].iloc[0]
            close([t.loc['all',key+'50_mm'],t.loc['all',key+'11_mm']],[m.full,m.reduced])
            if key=='D':
                assert t.loc['all','reversals']==m.reverse
    print('Verified 42 fits, 1,460 daily rows, both duration comparisons and Dutch deletion results.')


if __name__=='__main__':
    verify(sys.argv[1] if len(sys.argv)>1 else '.')
