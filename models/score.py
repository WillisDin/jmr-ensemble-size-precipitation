#!/usr/bin/env python3
"""Paired score checks after historical training. Run only after fit.py and thresholds.py."""
from csg import read, covered_panel, joint_panel, np, check, split, normalize, predict, crps, Path, argparse, json, time, csv, inputs
from fit import SEEDS, write, LEADS, RULES
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import pandas as pd

N=5000
TEST_SEED=7310
TARGETS=('twcrps','crps')


def paired_draws():
    rng=np.random.default_rng(TEST_SEED)
    for i in range(100):
        arr=np.r_[0,1+rng.choice(50,10,replace=False)]
        yield dict(draw=i,members11=' '.join(map(str,arr)),members5=' '.join(map(str,arr[:5])))


def parameters(out,h,rule):
    fits=out/('direct_fits.csv' if rule in ('report','explicit6') else ('rmi_fits.csv' if rule=='rmi' else 'fits.csv'))
    if rule in ('drop29','joint'):
        fits=out/f'{rule}_fits.csv'
    with fits.open() as f:
        values={(r['model'],int(r['train_seed'])):np.array([float(r[f'p{j}']) for j in range(13)])
                for r in csv.DictReader(f) if int(r['lead'])==h and r['rule']==rule}
    check(len(values)==5, "Missing fitted models")
    return values


def raw(x,y,u):
    outputs=[]
    m=x.shape[1]
    grid=2*np.arange(m)-m+1
    for a,b in ((np.maximum(x,u[:,None]),np.maximum(y,u)),(x.astype(float),y)):
        first=np.mean(np.abs(a-b[:,None]),axis=1)
        distance=np.sort(a,axis=1)@grid
        outputs.append([first-distance/(m*(m-1)),first-distance/m**2])
    return np.array(outputs).transpose(1,2,0)


def score(p,data,u,only_tail=False):
    k,t,d,_,_=predict(p,data)
    y=data[0]
    scale=np.maximum(u,1.)
    # Work in normalized units. CRPS is homogeneous in all dimensional inputs.
    shift=d+u/scale
    z=np.maximum(y-u/scale,0.)/shift
    tail=crps(k,t/shift,1.,z,np.flatnonzero(z))*(scale*shift)
    if only_tail:
        return tail
    full=crps(k,t,d,y,np.flatnonzero(y))*scale
    return np.column_stack((tail,full))


class Boot:
    def __init__(self,s,dates):
        _,_,_,country,_,d,st=s
        unique,first,site=np.unique(st,return_index=True,return_inverse=True)
        cid=country[first]
        groups=[np.where(cid==k)[0] for k in range(5)]
        weeks,wi=np.unique(pd.DatetimeIndex(dates).to_period('W-SUN'),return_inverse=True)
        m,n=len(weeks),len(unique)
        self.shape=m,n
        self.chunks=wi[d]*n+site
        self.times=np.empty((N,m));self.sites=np.empty((N,n))
        rng=np.random.default_rng(20260817)
        for i in range(N):
            self.times[i]=np.bincount(rng.integers(0,m,size=m),minlength=m)
            chosen=np.concatenate([rng.choice(j,size=len(j),replace=True) for j in groups])
            self.sites[i]=np.bincount(chosen,minlength=n)
        self.denom=self.sample(np.ones(len(d)))

    def sample(self,v):
        m,n=self.shape
        panel=np.bincount(self.chunks,weights=v,minlength=m*n).reshape(m,n)
        return np.sum((self.times@panel)*self.sites,axis=1)

    def interval(self,v,keep=None):
        if keep is None:
            res=self.sample(v)/self.denom
        else:
            res=self.sample(v*keep)/self.sample(keep.astype(float))
        return np.quantile(res,[.025,.975])


def analyze(inputs_job):
    root,out,h,rule,folder,reports,knmi=inputs_job
    tic=time.monotonic()
    head=dict(lead=h,rule=rule)
    params=parameters(out,h,rule)
    p=params['M2',0]
    name='drop29_thresholds.csv' if rule=='drop29' else ('direct_thresholds.csv' if reports else 'thresholds.csv')
    if knmi:
        name='joint_thresholds.csv'
    thresholds=pd.read_csv(out/name)
    u_all=thresholds[(thresholds.lead==h)&(thresholds.rule==rule)].sort_values('index').q95_mm.to_numpy()
    panel=joint_panel(root,h,reports,knmi,test=True) if knmi else (covered_panel(root,h,reports,rule,test=True) if reports else read(root,h,test=True))
    s=split(panel,np.ones(len(panel[0]),bool),u_all)
    x,y,u,c,w,idx,site=s
    dates=panel[0][idx]
    expected={24:82372,48:82367}[h] if reports else {'screen':71701,'drop29':62941}.get(rule,84111)
    check(len(y)==expected,"Unexpected test panel")
    boot=Boot(s,panel[0])
    fixed=normalize(s)
    q=score(p,fixed,u)
    pool=score(params['pooled',0],fixed,u)
    a,e=raw(x,y,u)
    outside=(dates<np.datetime64('2018-08-10'))|(dates>np.datetime64('2018-08-11'))
    summary=[];records=[];adapt=[];rank=[];effects=[]
    def contrast(name,left,right,draws=None,mask=None):
        for j,key in enumerate(TARGETS):
            ls,rs=left[:,j],right[:,j]
            diff=ls-rs
            low,high=boot.interval(diff,mask)
            if mask is not None:
                diff=diff[mask];ls=ls[mask];rs=rs[mask]
            summary.append(dict(**head,contrast=name,score=key,n=len(diff),
                first_mm=ls.mean(),second_mm=rs.mean(),delta_mm=diff.mean(),
                ci025=low,ci975=high,draw_mcse=(np.std(draws[:,j],ddof=1)/np.sqrt(len(draws)) if draws is not None else '')))
    contrast('M2_vs_adjusted',q,a)
    contrast('M2_vs_empirical',q,e)
    contrast('pooled_vs_M2',pool,q)
    contrast('M2_vs_adjusted_omit_Aug10_11',q,a,mask=outside)
    contrast('M2_vs_empirical_omit_Aug10_11',q,e,mask=outside)
    write(folder/f'benchmark_{h}_{rule}.csv',summary)
    print("51",h,rule,summary[0],flush=True)
    for design in ('original_unrestricted','control10'):
        selections=json.loads((root/f'results/step{h}_{design}_subsets.json').read_text())
        check(len(selections)==100, "Unexpected archived subset count")
        base_a=q[:,0]-a[:,0];base_e=q[:,0]-e[:,0]
        total=np.zeros((len(y),3))
        for i,sel in enumerate(selections):
            xm=x[:,sel]
            m2=score(p,inputs(xm,y,u,c,w),u,True)
            z=np.maximum(xm,u[:,None])
            v=np.mean(np.abs(z-np.maximum(y,u)[:,None]),axis=1)
            b=np.sort(z,axis=1)@(2*np.arange(11)-10)
            adj=v-b/110
            emp=v-b/121
            total+=np.column_stack((m2,adj,emp))
            for key,sel0 in (('all',slice(None)),('omit_Aug10_11',outside)):
                records.append(dict(**head,design=design,draw=i,sample=key,
                   m2_mm=m2[sel0].mean(),raw_adj_mm=adj[sel0].mean(),raw_emp_mm=emp[sel0].mean(),
                   delta_adj=(m2[sel0]-adj[sel0]).mean(),delta_emp=(m2[sel0]-emp[sel0]).mean()))
        total/=len(selections)
        for cv,ref,base in [('adj',1,base_a),('emp',2,base_e)]:
            for key,sel0 in [('all',np.ones(len(y),bool)),('omit_Aug10_11',outside)]:
                values=np.array([r['delta_'+cv] for r in records if r['design']==design and r['sample']==key])
                mean_diff=total[:,0]-total[:,ref]
                low,high=boot.interval(mean_diff,sel0)
                lo,hi=boot.interval(mean_diff-base,sel0)
                full=base[sel0].mean()
                check(abs(values.mean()-mean_diff[sel0].mean())<1e-11,"Subset-mean mismatch")
                rank.append(dict(**head,design=design,convention=cv,sample=key,n=int(sel0.sum()),
                    full_delta=full,mean_subset_delta=values.mean(),ci025=low,ci975=high,
                    draw_mcse=values.std(ddof=1)/10,
                    reversals=int(np.sum(values*full<0)),draws=len(values),
                    mean_shift=values.mean()-full,shift_ci025=lo,shift_ci975=hi))
    write(folder/f'rank_{h}_{rule}.csv',rank)
    write(folder/f'subsets_{h}_{rule}.csv',records)
    print("11",h,rule,rank[0],flush=True)
    sums=np.zeros((2+len(SEEDS),len(y),2))
    draws=[]
    for r in paired_draws():
        x11=x[:,np.fromstring(r['members11'],dtype=int,sep=' ')]
        x5=x11[:,:5]
        v11=inputs(x11,y,u,c,w);v5=inputs(x5,y,u,c,w)
        values=np.stack([score(p,v11,u),score(p,v5,u)]+[score(params['M2',seed],v5,u) for seed in SEEDS])
        sums+=values
        means=values.mean(axis=1)
        draws.append(means)
        for j,k in enumerate(TARGETS):
            adapt.append(dict(**head,draw=r['draw'],score=k,baseline11=means[0,j],
                  reduced5=means[1,j],matched5=means[2:,j].mean(),
                  **{f'matched_seed_{seed}':means[2+ii,j] for ii,seed in enumerate(SEEDS)}))
    draws=np.asarray(draws)
    sums/=len(draws)
    matched=sums[2:].mean(axis=0)
    mean5=draws[:,2:,:].mean(axis=1)
    contrast('unchanged5_vs_11',sums[1],sums[0],draws[:,1]-draws[:,0])
    contrast('matched5_vs_unchanged5',matched,sums[1],mean5-draws[:,1])
    contrast('matched5_vs_11',matched,sums[0],mean5-draws[:,0])
    contrast('matched5_vs_unchanged5_omit_Aug10_11',matched,sums[1],mask=outside)
    for i,seed in enumerate(SEEDS):
        contrast(f'matched_seed_{seed}_vs_unchanged5',sums[2+i],sums[1],draws[:,2+i]-draws[:,1])
    write(folder/f'adapt_{h}_{rule}.csv',adapt)
    write(folder/f'contrasts_{h}_{rule}.csv',summary)
    print('Done',h,rule,round(time.monotonic()-tic,1),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path);ap.add_argument('output',type=Path)
    ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--partial',type=Path,help="Intermediate table folder. Inputs are read from output.")
    ap.add_argument('--reports',type=Path,help='Evaluate both direct report rules using record_mask.csv.gz')
    ap.add_argument('--drop29',action='store_true',help='Evaluate 87 stations excluding all Belgian-file sites')
    ap.add_argument('--knmi',type=Path,help='In conjunction with --reports, evaluate the Dutch sensitivity')
    args=ap.parse_args()
    if args.knmi and not args.reports:
        ap.error('--knmi requires --reports')
    rules,prefix=(('report','explicit6'),'direct_') if args.reports else (('rmi',*RULES),'')
    if args.drop29:
        rules,prefix=('drop29',),'drop29_'
    if args.knmi:
        rules,prefix=('joint',),'joint_'
    root,out=args.root,args.output
    folder=args.partial or out/'detail'
    folder.mkdir(parents=True,exist_ok=True)
    if not args.reports and not args.drop29:
        write(out/'draws.csv',list(paired_draws()))
    tasks=[(root,out,h,rule,folder,args.reports,args.knmi) for rule,h in product(rules,LEADS)]
    with ProcessPoolExecutor(args.jobs) as workers:
        list(workers.map(analyze,tasks))
    for item in ('contrasts','rank','subsets','adapt'):
        rows=[]
        for _,_,h,rule,_,_,_ in tasks:
            with (folder/f'{item}_{h}_{rule}.csv').open() as f:
                rows.extend(csv.DictReader(f))
        write(out/f'{prefix}{item}.csv',rows)


if __name__=='__main__':
    main()
