"""Weather-sample sensitivity of conditional ranking reversals (paired, fixed sites).

python -B rank_weather.py PATH_TO_RESTORED_ARCHIVE NEW_OUTPUT_DIRECTORY
Requires numpy, pandas, scipy, plus the station inputs in package/inputs_local,
qc/tables/record_mask.csv.gz and external/stations.npz. No downloads or fitting.
Output is descriptive. Signs near a tie are discontinuous. The distribution of
counts across weather resamples is not a confidence interval or a predictive law.
"""
from pathlib import Path
import argparse
import json
import os
import sys
for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[var] = '1'
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

def weather_weights(times):
    """Preserve the original sample size and draw calendar in each year-quarter."""
    g = np.random.default_rng(20261027)
    quarters = times.to_period('Q')
    w = np.zeros((5000, len(times)))
    for q in quarters.unique():
        days = np.flatnonzero(quarters == q)
        n = len(days)
        starts = g.integers(0, n, size=(len(w), (n+6)//7, 1))
        positions = ((starts + np.arange(7)) % n).reshape(len(w), -1)[:, :n]
        w[:, days] = np.array([np.bincount(a, minlength=n) for a in positions])
        assert np.all(w[:, days].sum(1) == n)
    return w

def load(root, archive, h, fit, csg):
    data = root/'package/inputs_local'
    if fit=='frozen':
        params = np.array(json.loads((data/f'inputs/outputs/models/step{h}_m2_summary.json').read_text())['final_fit']['params'])
    else:
        pars = pd.read_csv(root/'models/direct_fits.csv')
        params = pars[(pars.lead==h)&(pars.rule=='report')&(pars.model=='M2')&(pars.train_seed==0)][[f'p{j}' for j in range(13)]].values.ravel()
    assert params.shape == (13,)
    path = root/'models'/('thresholds.csv' if fit=='frozen' else 'direct_thresholds.csv')
    thresholds = pd.read_csv(path)
    selected = thresholds[(thresholds.lead==h)&(thresholds.rule==('original' if fit=='frozen' else 'report'))].sort_values('index')
    if archive=='EUPP1718':
        panel = (csg.read(data,h,test=True) if fit=='frozen' else
                 csg.covered_panel(data,h,root/'qc/tables/record_mask.csv.gz','report',test=True))
        dates,xx,yy,countries = panel
        u = selected.q95_mm.values
        times = pd.DatetimeIndex(dates) - pd.Timedelta(hours=h)
        assert times.equals(pd.date_range('2017-01-01', periods=730)) and xx.shape==(730,122,51)
        draws = np.asarray(json.loads((data/f'results/step{h}_original_unrestricted_subsets.json').read_text()))
    else:
        with np.load(root/'external/stations.npz') as p:
            times = pd.DatetimeIndex(p['init'])
            assert times.equals(pd.date_range('2021-01-01', periods=365))
            assert p['leads'].tolist()==[18,24,42,48]
            station_ids = p['station_id']
            k = h//24-1
            xx = np.diff(p['tp_m'].astype(float)[...,2*k:2*k+2],axis=-1)[...,0]*1000.
            yy = p['y_mm'][:,:,k]
        assert xx.shape==(365,30,50)
        countries = np.full(30,4,dtype=int)
        u = selected[selected.country=='netherlands'].set_index('station_id').loc[station_ids].q95_mm.values
        ref = pd.read_csv(root/'models/thresholds.csv')
        uf = ref[(ref.lead==h)&(ref.rule=='original')&(ref.country=='netherlands')].set_index('station_id').loc[station_ids].q95_mm.values
        np.testing.assert_allclose(u,uf,atol=1e-12,rtol=0.,equal_nan=True)
        draws = np.loadtxt(root/'external/reference/subsets_1based.csv',delimiter=',',dtype=int)-1
        gen = np.random.default_rng(20261229)
        np.testing.assert_array_equal(draws,np.stack([gen.choice(50,11,replace=False) for _ in range(100)]))
    assert draws.shape==(100,11) and all(len(set(draw))==11 for draw in draws)
    assert draws.min()>=0 and draws.max()<xx.shape[-1]
    day,site = np.where(np.isfinite(u+yy)&np.isfinite(xx).all(2)&(xx.min(2)>-.1))
    assert len(day)==(10213 if archive=='WB2021' else (84111 if fit=='frozen' else {24:82372,48:82367}[h]))
    y = np.maximum(yy[day,site],0.)
    phase = (times+pd.Timedelta(hours=h)).day_of_year.values[day]*(2*np.pi/365.25)
    intercept = params[countries[site]] + params[5]*np.sin(phase) + params[6]*np.cos(phase)
    return times,draws,day,np.maximum(xx[day,site],0.),y,u[site],params,intercept

def verify(root,archive,h,fit,loss,diff,weather_loss,weather_diff):
    """Check all 100 subset scores and the full case against the reference tables."""
    limit = 1e-9
    def compare(a,b):
        np.testing.assert_allclose(a,b,atol=limit,rtol=0)
    def ci(data):
        return np.quantile(data,[.025,.975])
    columns = []
    if archive=='WB2021':
        def get(name):
            a = pd.read_csv(root/f'external/reference/{name}.csv')
            return a[(a['mode']=='plan')&(a.archive==archive)&(a.lead==h)&(a.fit==fit)]
        scores = get('scores').set_index('metric')
        draws = get('draw_stats').sort_values('draw')
        columns.append((loss,np.r_[scores.loc['CSG','full'],draws.loss]))
        columns.append((diff,np.r_[scores.loc['Dadj','full'],draws.D_adjusted]))
        for metric,m in [('CSG',weather_loss),('Dadj',weather_diff)]:
            r=scores.loc[metric]
            compare(ci(m[:,0]),r[['full_low','full_high']].to_numpy(float))
            compare(ci(m[:,1:].mean(1)),r[['reduced_low','reduced_high']].to_numpy(float))
            compare(ci(m[:,1:].mean(1)-m[:,0]),r[['low','high']].to_numpy(float))
    elif fit=='frozen':
        res=root/'package/inputs_local/results'
        f=pd.read_csv(res/'model_scores.csv')
        f=f[f.lead==h].set_index('model').twcrps_mm
        d=pd.read_csv(res/'member_subset_scores.csv')
        d=d[(d.lead==h)&(d.design=='original_unrestricted')].sort_values('replicate')
        columns.append((loss,np.r_[f['M2'],d.m2]))
        columns.append((diff,np.r_[f['M2']-f['RAW adjusted'],d.difference_adjusted]))
        ft=pd.read_csv(root/'package/tables/bootstrap.csv')
        compare(ci(weather_diff[:,0]),ft[(ft.lead==h)&(ft.time=='quarter_7d')&(ft.stations=='fixed')][['low','high']].values.ravel())
        st=pd.read_csv(root/'package/tables/member_daily_stability.csv')
        st=st[(st.lead==h)&(st.design=='original_unrestricted')].set_index('metric')
        for name,v in [('m2_shift',weather_loss[:,1:].mean(1)-weather_loss[:,0]),
                       ('difference_adjusted_reduced',weather_diff[:,1:].mean(1)),
                       ('difference_adjusted_shift',weather_diff[:,1:].mean(1)-weather_diff[:,0])]:
            compare(ci(v),st.loc[name,['low','high']].to_numpy(float))
    else:
        f=pd.read_csv(root/'models/direct_contrasts.csv')
        f=f[(f.lead==h)&(f.rule=='report')&(f.contrast=='M2_vs_adjusted')&(f.score=='twcrps')].iloc[0]
        d=pd.read_csv(root/'models/direct_subsets.csv')
        d=d[(d.lead==h)&(d.rule=='report')&(d.design=='original_unrestricted')&(d['sample']=='all')].sort_values('draw')
        columns.append((loss,np.r_[f.first_mm,d.m2_mm]))
        columns.append((diff,np.r_[f.delta_mm,d.delta_adj]))
    for computed,stored in columns:compare(computed,stored)
    np.testing.assert_array_equal(diff[0]*diff[1:]<0,columns[1][1][0]*columns[1][1][1:]<0)
    return max(abs(x-y).max() for x,y in columns)

def run(root,archive,h,fit,csg,evaluate):
    times,draws,day,x,y,u,params,intercept = load(root,archive,h,fit,csg)
    n = np.bincount(day,minlength=len(times))
    assert n.min()>0
    def scores(z):
        loss = evaluate(z,y,u,np.maximum(1,u),intercept,params,True)
        m = z.shape[1]
        a = np.sort(np.maximum(z-u[:,None],0.),axis=1)
        b = np.maximum(y-u,0.)
        raw = np.mean(np.abs(a-b[:,None]),axis=1)-a@(2*np.arange(m)+1-m)/(m*(m-1))
        return np.stack([np.bincount(day,weights=v,minlength=len(n)) for v in (loss,loss-raw)])
    # Full input is column 0, followed by the 100 fixed draws.
    losses, differences = np.stack([scores(x)]+[scores(x[:,draw]) for draw in draws],axis=-1)
    loss = losses.sum(0)/n.sum()
    diff = differences.sum(0)/n.sum()
    weights = weather_weights(times)
    den = (weights@n)[:,None]
    L,D = (weights@v/den for v in (losses,differences))
    err = verify(root,archive,h,fit,loss,diff,L,D)
    rev = np.sum(D[:,1:]*D[:,0,None]<0,axis=1)
    inc = np.sum(L[:,1:] > L[:,0,None],axis=1)
    dL = L[:,1:].mean(1)-L[:,0]
    dD = D[:,1:].mean(1)-D[:,0]
    assert np.all(np.isfinite(D)) and not np.any(D==0)
    result = dict(archive=archive,lead=h,fit=fit,m=x.shape[1],n=n.sum(),full_D=diff[0],mean_D11=diff[1:].mean(),
        loss_change=loss[1:].mean()-loss[0],loss_increases=(loss[1:]>loss[0]).sum(),reversals=(diff[1:]*diff[0]<0).sum(),
        resamples=len(weights),no_reversal=(rev==0).sum(),all_reversed=(rev==100).sum(),full_D_negative=(D[:,0]<0).sum(),
        mean_D11_negative=(D[:,1:].mean(1)<0).sum(),positive_loss_change=(dL>0).sum(),positive_D_change=(dD>0).sum(),
        max_replay_error_mm=err)
    for label,vals in [('reversals',rev),('loss_increases',inc)]:
        for pct in (5,25,50,75,95):
            result[f'{label}_q{pct}']=int(np.quantile(vals,pct/100,method='inverted_cdf'))
    print(archive,h,fit,'n',n.sum(),'counts',result['reversals'],result['loss_increases'],
          'resampled 0,100',result['no_reversal'],result['all_reversed'],'positive dL',result['positive_loss_change'],'max diff',err,flush=True)
    hist = pd.DataFrame(dict(archive=archive,lead=h,fit=fit,count=np.arange(101),reversal_frequency=np.bincount(rev,minlength=101),
        loss_increase_frequency=np.bincount(inc,minlength=101)))
    return result,hist

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--leads',type=int,nargs='+',default=[48,24],choices=[24,48])
    args=p.parse_args()
    root=args.archive.resolve()
    assert not args.output.exists(), 'Choose a new output directory.'
    sys.path[:0]=[str(root/'package'),str(root/'models')]
    import csg
    from m2_replay import evaluate
    records=[];hist=[]
    for h in args.leads:
        for archive in ('WB2021','EUPP1718'):
            for fit in ('frozen','report'):
                r,f=run(root,archive,h,fit,csg,evaluate)
                records.append(r);hist.append(f)
    args.output.mkdir(parents=True,exist_ok=False)
    pd.DataFrame(records).to_csv(args.output/'rank_sensitivity.csv',index=False,float_format='%.12g')
    pd.concat(hist,ignore_index=True).to_csv(args.output/'rank_histogram.csv',index=False)

if __name__=='__main__':
    main()
