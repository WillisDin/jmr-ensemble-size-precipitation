"""Generate all scores from a restored archive. Use a fresh output directory."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import argparse
import sys
import time
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from analog import Analog, COUNTRIES, empirical_loss


def evaluate(inputs):
    root, h, out, workers = inputs
    t = time.monotonic()
    model = Analog(root, h, workers=workers)
    p = root/'package/inputs_local'
    sys.path.insert(0, str(root/'package'))
    import m2_replay
    x,y,u,doy,country,day = m2_replay.load_cases(p,h,with_index=True)
    assert x.shape == (84111,51) and (u>=.099).all()
    meta = pd.read_parquet(p/f'results/step{h}_augmented_scores.parquet',
                           columns=['date','country','station','q95_mm','obs_mm'])
    meta = meta.sort_values(['country','date','station']).reset_index(drop=True)
    np.testing.assert_allclose(y,meta.obs_mm)
    np.testing.assert_allclose(u,meta.q95_mm)
    np.testing.assert_allclose(u,np.concatenate(model.thresholds)[meta.station.to_numpy()],rtol=0,atol=1.e-11)
    valid = pd.DatetimeIndex(meta.date)
    times = pd.date_range('2017-01-01',periods=730)
    np.testing.assert_array_equal(times[day]+pd.Timedelta(hours=h),valid)
    np.testing.assert_array_equal(valid.day_of_year,doy)
    rng = np.random.default_rng(20261229+h)
    slots = rng.choice(len(x),size=16,replace=False)
    # Verification values are used here to test the scoring formula only.
    # The search depends on x, doy, country and the historical limits alone.
    selected = model.score(x[slots],y[slots],u[slots],doy[slots],country[slots],ks=(50,100))
    from analog import features
    for j, row in enumerate(slots):
        c, r = country[row], max(1., u[row])
        q = features(x[[row]],np.array([r]),doy[[row]])
        dist = np.square(model.trees[c].data-q).sum(1)
        idx = np.lexsort((model.priorities[c],dist))[:100]
        for pos,n in enumerate((50,100)):
            z=np.maximum(0., model.values[c][idx[:n]]*r-u[row])
            test=np.abs(z-max(0.,y[row]-u[row])).mean() - 0.5*np.abs(z[:,None]-z).mean()
            np.testing.assert_allclose(test,selected[pos,j],rtol=0,atol=1.e-12)
    params = np.array(json.loads((p/f'inputs/outputs/models/step{h}_m2_summary.json').read_text())['final_fit']['params'])
    phase = doy*2*np.pi/365.25
    intercept = params[country]+params[5]*np.sin(phase)+params[6]*np.cos(phase)
    ids=json.loads((p/f'results/step{h}_original_unrestricted_subsets.json').read_text())
    assert len(ids)==100 and all(len(list(set(a)))==len(a)==11 for a in ids)
    reference=pd.read_csv(p/'results/member_subset_scores.csv').query("lead==@h and design=='original_unrestricted'").sort_values('replicate')
    draws=[]
    for j,ix in enumerate([list(range(51))]+ids):
        members=x[:,ix]
        a50,a100=model.score(members,y,u,doy,country,ks=(50,100))
        emp,adj,dist=empirical_loss(members,y,u,adjusted=True)
        cs=m2_replay.evaluate(members,y,u,np.maximum(u,1.),intercept,params,tail_only=True)
        mat=np.column_stack((a50,a100,emp,adj,cs))
        col=['a50','a100','emp','adj','csg']
        draws.append({'lead':h,'draw':j-1,'members':len(ix),**dict(zip(col,mat.mean(0)))})
        if j==0:
            full=mat
            expected=(1/11-1/51)*dist
            reduced=np.zeros_like(full)
        else:
            reduced+=mat/100.
            ref=reference.iloc[j-1]
            assert ref.replicate==j-1
            np.testing.assert_allclose(mat.mean(0)[2:],[ref.raw_empirical,ref.raw_adjusted,ref.m2],rtol=0,atol=1.e-9)
        if j%20==0:print(f'{h}h draw {j} {time.monotonic()-t:.1f}s',flush=True)
    totals=pd.DataFrame(np.column_stack((np.ones_like(y),expected,full,reduced)),columns=['n','expected']+[z+str(i) for i in (51,11) for z in col])
    totals['n']=totals.n.astype(int)
    daily=totals.groupby(day,sort=True).sum().reset_index(drop=True)
    daily.insert(0,'init',times)
    wk=valid.to_period('W-SUN').start_time
    weekly=totals.groupby([wk.rename('monday'),meta.station,pd.Series(country,name='file_index')],sort=True).sum().reset_index()
    for df in [daily,weekly]:df.insert(0,'lead',h)
    return daily,weekly,pd.DataFrame(draws)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('root',type=Path)
    a.add_argument('output',type=Path)
    a.add_argument('--parallel',action='store_true',help='Two leads in parallel and two query threads per lead')
    args=a.parse_args()
    root=args.root.resolve()
    out=args.output.resolve()
    out.mkdir(exist_ok=False,parents=True)
    work=[(root,h,out,2 if args.parallel else 1) for h in [24,48]]
    if args.parallel:
        with ProcessPoolExecutor(max_workers=2) as pool:
            results=list(pool.map(evaluate,work))
    else:
        results=list(map(evaluate,work))
    for j,name in enumerate(['daily','weekly','draws']):
        pd.concat([entry[j] for entry in results],ignore_index=True).to_csv(out/(name+'.csv'),index=False,float_format='%.15g')
    from stats import summarize
    summarize(root,out,write=True)

if __name__=='__main__':
    main()
