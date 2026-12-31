"""Paired skill differences, screen-specific loss ratios, and Dutch weather checks."""
import os,sys,json
from pathlib import Path
for key in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor

def setup(root,h,rule):
    sys.path[:0]=[str(root/f) for f in ['rank','models','package']]
    import score as sc
    import rank_weather as rw
    import m2_replay as orig
    src=root/'package/inputs_local'
    mod=root/'models'
    mask=root/'qc/tables/record_mask.csv.gz'
    knmi=root/'external/reference/knmi_replacement.csv.gz'
    times=pd.date_range('2017-01-01',periods=730)
    if rule=='archived':
        x,y,u,doy,c,idx=orig.load_cases(src,h,with_index=True)
        p=np.array(json.loads((src/f'inputs/outputs/models/step{h}_m2_summary.json').read_text())['final_fit']['params'])
        phi=doy*(2*np.pi/365.25)
        chk=pd.read_csv(src/'results/member_subset_scores.csv').rename(columns=dict(replicate='draw',m2='m2_mm',raw_empirical='raw_emp_mm'))
    else:
        prefix={'report':'direct_','explicit6':'direct_','drop29':'drop29_','joint':'joint_'}.get(rule,'')
        th=pd.read_csv(mod/(prefix+'thresholds.csv')).query("lead==@h and rule==@rule").sort_values('index').q95_mm.values
        if rule=='joint':panel=sc.joint_panel(src,h,mask,knmi,test=True)
        elif prefix=='direct_':panel=sc.covered_panel(src,h,mask,rule,test=True)
        else:panel=sc.read(src,h,test=True)
        x,y,u,c,phi,idx,station=sc.split(panel,np.ones(730,dtype=bool),th)
        assert np.array_equal(panel[0].astype('datetime64[D]'),times.values.astype('datetime64[D]')+h//24)
        p=sc.parameters(mod,h,rule)['M2',0]
        chk=pd.read_csv(mod/(prefix+'subsets.csv')).query("rule==@rule and sample=='all'")
    chk=chk.query("lead==@h and design=='original_unrestricted'").sort_values('draw')
    draws=json.loads((src/f'results/step{h}_original_unrestricted_subsets.json').read_text())
    assert len(draws)==len(chk)==100
    intercept=p[c]+p[5]*np.sin(phi)+p[6]*np.cos(phi)
    r=np.maximum(1.,u)
    def score(f):
        L=orig.evaluate(f,y,u,r,intercept,p,True)
        z=np.sort(np.maximum(0.,f-u[:,None]),axis=1)
        m=z.shape[1];j=np.arange(1,m)
        dispersion=np.diff(z,axis=1)@(j*(m-j))/(m*(m-1))
        empirical=np.abs(z-np.maximum(0,y-u)[:,None]).mean(1)-dispersion*(m-1)/m
        return L,empirical,dispersion
    l0,r0,B=score(x)
    l1,r1=np.zeros((2,len(y)))
    day_components=[]
    for choice,ref in zip(draws,chk.itertuples()):
        l,emp,_=score(x[:,choice])
        np.testing.assert_allclose([l.mean(),emp.mean()],[ref.m2_mm,ref.raw_emp_mm],atol=1e-9,rtol=0.)
        l1+=l/len(draws);r1+=emp/len(draws)
        if rule=='archived':day_components.append([np.bincount(idx,weights=v) for v in [l,emp]])
    def daily(arr):return np.bincount(idx,weights=arr,minlength=730)
    daily6=np.stack([daily(v) for v in (np.ones_like(y),l0,r0,l1,r1,B*(1/11-1/51))],axis=1)
    w=rw.weather_weights(times)
    def block(length):
        rng=np.random.default_rng(20261027);qq=times.to_period('Q')
        weights=np.zeros_like(w)
        for q in qq.unique():
            ids=np.flatnonzero(qq==q);n=len(ids)
            starts=rng.integers(0,n,size=(5000,(n+length-1)//length,1))
            sampled=((starts+np.arange(length))%n).reshape(5000,-1)[:,:n]
            weights[:,ids]=np.array([np.bincount(a,minlength=n) for a in sampled])
        return weights
    def record(mat,lab):
        nn,a,b,g,j,den=mat.T
        out=dict(lead=h,rule=rule,scheme=lab,n=len(y),L51=a[0]/nn[0],R51=b[0]/nn[0],L11=g[0]/nn[0],R11=j[0]/nn[0],S51_pct=100*(1-a[0]/b[0]),S11_pct=100*(1-g[0]/j[0]))
        for k,v in [('dL',(g-a)/nn),('emp_expected',den/nn),('ratio',(g-a)/den),('skill_pp',100*(a/b-g/j)),('skill_fixed_pp',100*(a/b-g/b)),('skill_expected_pp',100*(a/b-g/(b+den))),('skill_rawpart_pp',100*(g/b-g/j))]:
            lo,hi=np.quantile(v[1:],[.025,.975])
            out[k]=v[0];out[k+'_lo']=lo;out[k+'_hi']=hi
        return out
    d0=daily6.sum(0)
    out=[record(np.vstack([d0,w@daily6]),'weather7')]
    cases=[]
    if rule=='archived':
        for length in [14,28]:
            out.append(record(np.vstack([d0,block(length)@daily6]),f'weather{length}'))
        # Additional check including Monte Carlo variation in the estimated average over draws.
        a=np.stack(day_components)
        rng=np.random.default_rng(202701)
        counts=rng.multinomial(100,np.full(100,.01),size=5000)
        mat=w@daily6
        for col in (0,1):
            mat[:,col+3]=((w@a[:,col].T)*counts).sum(1)/100
        out.append(record(np.vstack([d0,mat]),'weather7_draws'))
        dates=(times+pd.Timedelta(hours=h)).strftime('%Y-%m-%d').to_numpy()
        nl=c==4
        N=daily(nl.astype(float));loss=daily(nl*(l1-l0))
        assert N.sum() in (20093,20094) and np.all(N>=27)
        for name,lo,hi in [('January','2017-01-12','2017-01-15'),('August','2018-08-10','2018-08-11'),('Jan_case','2017-01-13','2017-01-13'),('Aug_case','2018-08-10','2018-08-10')]:
            sel=(dates>=lo)&(dates<=hi)
            for region,mm in [('Dutch',nl),('Europe',np.ones(len(y),dtype=bool))]:
                use=mm&sel[idx]
                cases.append(dict(lead=h,region=region,group=name,n=use.sum(),L51=l0[use].mean(),L11=l1[use].mean(),dL=(l1[use]-l0[use]).mean(),rest_dL=(l1[mm&~sel[idx]]-l0[mm&~sel[idx]]).mean()))
        # Classify complete-network Dutch forecasts before any use of verifying observations.
        q=pd.read_csv(mod/'thresholds.csv').query("lead==@h and rule=='original' and country=='netherlands'").sort_values('index').used.values
        with np.load(src/'evidence/netherlands_steps24_48.npz') as z:
            xx=z['forecast_tp_m'][q,:,:,h//24-1].transpose(2,0,1).astype(float)*1000
        assert xx.shape==(730,28,51) and np.isfinite(xx).all() and xx.min()>-.1
        xx=np.maximum(xx,0)
        for feature,metric in [('amount',xx.mean((1,2))),('spread',xx.std(2,ddof=1).mean(1))]:
            cut=np.median(metric)
            sel=metric>=cut
            for sample,keep in [('all',np.ones(len(dates),dtype=bool)),('no_cases',~(((dates>='2017-01-12')&(dates<='2017-01-15'))|((dates>='2018-08-10')&(dates<='2018-08-11'))))]:
                d=dict(lead=h,region='Dutch',group=feature+'_'+sample,threshold=cut,n=N[keep].sum())
                vs=[]
                for which,m in [('high',sel&keep),('low',~sel&keep)]:
                    v=np.r_[loss[m].sum()/N[m].sum(),(w@(loss*m))/(w@(N*m))]
                    d[which+'_days']=m.sum();d[which+'_n']=N[m].sum();d[which+'_dL']=v[0]
                    vs.append(v)
                diff=vs[0]-vs[1]
                d['contrast']=diff[0];d['lo'],d['hi']=np.quantile(diff[1:],[.025,.975])
                cases.append(d)
    print(h,rule,out[0]['ratio'],out[0]['skill_pp'],flush=True)
    return out,cases
def worker(job):return setup(*job)
if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    dest=Path(sys.argv[2]);dest.mkdir(exist_ok=False,parents=True)
    jobs=[(root,h,r) for r in ('archived','original','report','drop29','screen','rmi','explicit6','joint') for h in (24,48)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        R=list(pool.map(worker,jobs))
    for i,key in enumerate(['skill','dutch']):
        pd.DataFrame([row for t in R for row in t[i]]).to_csv(dest/(key+'.csv'),index=False,float_format='%.12g')
