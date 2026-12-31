#!/usr/bin/env python3
"""Historical tuning and final refitting. All external files are read-only inputs."""
from csg import (historical,check,np,Path,split,limits,normalize,short,pilot,solve,curvature,
                 validate,json,time,csv,argparse)
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from functools import lru_cache

LEADS=(24,48)
RULES=('original','screen')
PENALTIES=(.1,.01,0.,1.)
SEEDS=(7311,7312,7313)
CACHE=lru_cache(maxsize=1)(historical)


def write(path,rows):
    with path.open("x",newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def fold(args):
    root,folder,h,rule,index,mask=args
    path=folder/f'fold_{h}_{rule}_{index}.csv'
    if path.exists():
        return
    tic=time.monotonic()
    panel=CACHE(root,h,mask)
    years=panel[0].astype('datetime64[Y]').astype(int)+1970
    first=1997+4*index
    hold=(years>=first)&(years<first+4)
    u=limits(panel[2],~hold,rule)
    tr=normalize(split(panel,~hold,u))
    va=normalize(split(panel,hold,u))
    sub=short(tr)
    p=pilot(sub)
    H=curvature(p,sub)
    rows=[]
    for penalty in PENALTIES:
        init=rows[0]['p'] if penalty==1. else p
        p,info=solve(tr,penalty,init,H)
        rows.append(dict(lead=h,rule=rule,fold=index+1,year_start=first,year_end=first+3,
                         stations=int(np.isfinite(u).sum()),penalty=penalty,n_valid=len(va[0]),
                         validation_crps_standardized=validate(p,va),**info,p=p))
    for r in rows:
        r.update({f'p{j}':a for j,a in enumerate(r.pop('p'))})
    write(path,rows)
    print('CV',h,rule,first,round(time.monotonic()-tic,1),[r['iterations'] for r in rows],flush=True)


def choose(root,folder,out,rules,prefix):
    archived={}
    for h in LEADS:
        ref=json.loads((root/f'inputs/outputs/models/step{h}_m2_summary.json').read_text())
        archived[h]={r['lambda_l2']:r['validation_crps_std'] for r in ref['lambda_means']}
    summary=[];cv=[];chosen={}
    for h,rule in product(LEADS,rules):
        losses={penalty:[] for penalty in PENALTIES}
        for i in range(5):
            with (folder/f'fold_{h}_{rule}_{i}.csv').open() as f:
                for r in csv.DictReader(f):
                    cv.append(r)
                    losses[float(r['penalty'])].append(float(r['validation_crps_standardized']))
        check(all(len(a)==5 for a in losses.values()),"Missing CV rows")
        means={k:float(np.mean(v)) for k,v in losses.items()}
        minimum=min(means.values())
        pick=max(k for k in means if means[k]<=1.001*minimum)
        chosen[h,rule]=pick
        for k in sorted(means):
            summary.append(dict(lead=h,rule=rule,penalty=k,cv_mean=means[k],
                         rel_gap_pct=100*(means[k]/minimum-1),selected=(k==pick),
                         original_archived=archived[h][k] if rule=='original' else '',
                         replay_minus_archive=means[k]-archived[h][k] if rule=='original' else ''))
    write(out/(prefix+'cv_folds.csv'),cv);write(out/(prefix+'cv_choices.csv'),summary)
    print('Selected penalties',chosen,flush=True)
    return chosen


def final(args):
    root,folder,h,rule,seed,penalty,mask=args
    path=folder/f'final_{h}_{rule}_{seed}.csv'
    if path.exists():
        return
    tic=time.monotonic()
    panel=CACHE(root,h,mask)
    train=np.ones(len(panel[0]),dtype=bool)
    u=limits(panel[2],train,rule)
    ns=int(np.isfinite(u).sum())
    check(ns==dict(original=116,screen=99,rmi=116,report=116,explicit6=116,drop29=87,joint=116)[rule],"Wrong station count")
    tr=normalize(split(panel,train,u,seed))
    sub=short(tr);p=pilot(sub);H=curvature(p,sub)
    rows=[]
    for pooled in ([False] if seed else [False,True]):
        lam=0. if pooled else penalty
        p,info=solve(tr,lam,p,H,pooled)
        rows.append(dict(lead=h,rule=rule,stations=ns,model='pooled' if pooled else 'M2',
                       train_seed=seed,train_members=5 if seed else 11,penalty=lam,**info,
                       **{f'p{j}':v for j,v in enumerate(p)}))
    write(path,rows)
    print('Final',h,rule,seed,round(time.monotonic()-tic,1),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path);ap.add_argument('output',type=Path)
    ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--cache',type=Path,help='Optional private checkpoint directory for this run')
    ap.add_argument('--mask',type=Path,help='Run the metadata analysis only, supplying station_mask.csv')
    ap.add_argument('--reports',type=Path,help='Fit both direct-report rules using record_mask.csv.gz')
    ap.add_argument('--drop29',action='store_true',help='Omit the full Belgian file')
    ap.add_argument('--knmi',type=Path,help='In conjunction with --reports, fit the joint Dutch sensitivity only')
    args=ap.parse_args()
    if args.knmi and not args.reports:
        ap.error('--knmi requires --reports')
    rules,prefix=(('rmi',),'rmi_') if args.mask else (RULES,'')
    if args.reports:
        rules,prefix=('report','explicit6'),'direct_'
    if args.drop29:
        rules,prefix=('drop29',),'drop29_'
    if args.knmi:
        rules,prefix=('joint',),'joint_'
    def mask(r):
        if args.knmi:
            return (args.reports,r,args.knmi)
        if args.drop29:
            return 'drop29'
        return (args.reports,r) if args.reports else args.mask
    root,out=args.root,args.output
    out.mkdir(exist_ok=True,parents=True)
    folder=args.cache or out/'checkpoints'
    folder.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(args.jobs) as workers:
        list(workers.map(fold,[(root,folder,h,r,i,mask(r)) for i,r,h in product(range(5),rules,LEADS)]))
        chosen=choose(root,folder,out,rules,prefix)
        tasks=[(root,folder,h,r,seed,chosen[h,r],mask(r)) for seed,h,r in product((0,*SEEDS),LEADS,rules)]
        list(workers.map(final,tasks))
    rows=[]
    for _,_,h,r,seed,_,_ in tasks:
        with (folder/f'final_{h}_{r}_{seed}.csv').open() as f:
            rows.extend(csv.DictReader(f))
    write(out/(prefix+'fits.csv'),rows)


if __name__=='__main__':
    main()
