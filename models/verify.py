#!/usr/bin/env python3
"""Validate the model tables and recompute finite-population RAW design expectations."""
from csg import (np, Path, check, argparse, read, covered_panel, joint_panel, split,
                 normalize, loss, validate, predict, historical, limits)
from fit import write
from score import parameters
import pandas as pd
from itertools import product

RULES={"original":"","screen":"","rmi":"rmi_","report":"direct_","explicit6":"direct_",
       "drop29":"drop29_","joint":"joint_"}


def get(out,rule,h,key):
    prefix=RULES[rule]
    if key not in ('cv_folds','cv_choices','fits') and rule=='rmi':
        prefix=''
    data=pd.read_csv(out/(prefix+key+'.csv'))
    return data[(data.lead==h)&(data.rule==rule)]


def close(a,b,tol=1e-11):
    np.testing.assert_allclose(a,b,rtol=0,atol=tol)


def audit(root,out,coverage,meta,knmi,h,rule):
    if rule=='joint':
        panel=joint_panel(root,h,coverage,knmi,test=True)
        train=historical(root,h,(coverage,rule,knmi))
    elif rule in ('report','explicit6'):
        panel=covered_panel(root,h,coverage,rule,test=True)
        train=historical(root,h,(coverage,rule))
    else:
        panel=read(root,h,test=True)
        selection={'original':None,'screen':None,'rmi':meta,'drop29':'drop29'}[rule]
        train=historical(root,h,selection)
    check(train[0].max()<np.datetime64('2017-01-01')<=panel[0].min(),"Training overlap")
    u=limits(train[2],np.ones(len(train[0]),bool),rule)
    supplied=get(out,rule,h,'thresholds').sort_values('index').q95_mm.to_numpy()
    close(u,supplied)
    s=split(panel,np.ones(len(panel[0]),bool),supplied)
    x,y,q,c,_,idx,site=s
    dates=panel[0][idx]
    folds=get(out,rule,h,'cv_folds')
    fits=get(out,rule,h,'fits')
    goals=get(out,rule,h,'cv_choices')
    check(len(folds)==20 and len(fits)==5 and folds.converged.all() and fits.converged.all(),"Missing fits")
    means=folds.groupby('penalty').validation_crps_standardized.mean()
    close(means.values,goals.sort_values('penalty').cv_mean.values)
    pick=means[means<=means.min()*1.001].index.max()
    close(fits[fits.model=='M2'].penalty,pick)
    close(goals[goals.selected].penalty,pick)
    parms=parameters(out,h,rule)
    checks=[]
    for r in fits.itertuples():
        data=normalize(split(train,np.ones(len(train[0]),bool),u,r.train_seed))
        p=parms[r.model,r.train_seed]
        actual,g=loss(p,data,np.flatnonzero(data[0]),r.penalty)
        if r.model=='pooled':
            close(p[:5],p[0])
            g=np.r_[g[:5].sum(),g[5:]]
        check(len(data[0])==r.n_train and r.stations==len(np.unique(site)), "Sample count")
        close(r.objective,actual,5e-10)
        close(np.max(abs(g)),r.gradient_inf,1e-8)
        checks.append(abs(actual-r.objective))
    # A finite-difference audit at non-optimal parameters on a small training sample.
    small=tuple(a[::323] for a in data)
    probe=parms['M2',0]+np.linspace(-.07,.04,13)
    wet=np.flatnonzero(small[0])
    def scalar(p):
        cc=p[np.unique(small[1])]
        return validate(p,small)+.1*np.var(cc)
    numeric=np.array([(scalar(probe+v)-scalar(probe-v))/2e-5 for v in np.eye(13)*1e-5])
    analytic=loss(probe,small,wet,.1)[1]
    ge=float(np.max(np.abs(numeric-analytic)))
    check(ge<1e-7,"Gradient mismatch")
    summary=get(out,rule,h,'contrasts')
    check(np.all(summary.ci025<=summary.ci975),"Interval order")
    close(summary.first_mm-summary.second_mm,summary.delta_mm)
    for m,b in get(out,rule,h,'adapt').groupby('score'):
        close(b.matched5,b[[f'matched_seed_{seed}' for seed in [7311,7312,7313]]].mean(axis=1))
        for label,left,right in [('matched5_vs_11','matched5','baseline11'),
                    ('matched5_vs_unchanged5','matched5','reduced5'),('unchanged5_vs_11','reduced5','baseline11')]:
            row=summary[(summary.contrast==label)&(summary.score==m)].iloc[0]
            close(row.delta_mm,(b[left]-b[right]).mean())
            close(row.draw_mcse,(b[left]-b[right]).std()/10)
    # For a uniform sample of 11, adjusted expectation is unchanged. For a control
    # with 10 perturbations, use the exact probabilities for both types of pairs.
    z=np.maximum(x,q[:,None]);v=np.maximum(y,q)
    dist=np.abs(z-v[:,None]);bb=np.sort(z,axis=1)@(2*np.arange(51)-50)
    bc=np.mean(np.abs(z[:,1:]-z[:,:1]),axis=1)
    bp=(bb-50*bc)/1225
    subsets=get(out,rule,h,'subsets')
    rank=get(out,rule,h,'rank')
    result=[]
    for r in rank.itertuples():
        keep=np.ones(len(y),bool) if r.sample=='all' else ((dates<np.datetime64('2018-08-10'))|(dates>np.datetime64('2018-08-11')))
        check(keep.sum()==r.n,"Exclusion denominator")
        sub=subsets[(subsets.design==r.design)&(subsets['sample']==r.sample)]
        vals=sub['delta_'+r.convention]
        close(vals.mean(),r.mean_subset_delta)
        close(vals.std()/10,r.draw_mcse)
        check(len(sub)==100 and int(np.sum(vals*r.full_delta<0))==r.reversals,"Sign count")
        correction=int(r.convention=='adj')
        if r.design=='original_unrestricted':
            exact=dist.mean(axis=1)-bb*10/(51*50*(11-correction))
        else:
            exact=(dist[:,0]+10*dist[:,1:].mean(axis=1))/11-(10*bc+45*bp)/(11*(11-correction))
        expected=exact[keep].mean()
        ref=sub['raw_'+r.convention+'_mm']
        # M2 is still a Monte Carlo mean. Only RAW is integrated exactly.
        result.append(dict(lead=h,rule=rule,design=r.design,convention=r.convention,sample=r.sample,n=r.n,
           exact_raw_mm=expected,draw_raw_mean_mm=ref.mean(),draw_raw_mcse=ref.std()/10,
           m2_draw_mean_mm=sub.m2_mm.mean(),m2_draw_mcse=sub.m2_mm.std()/10,
           paired_draw_contrast_mm=r.mean_subset_delta,hybrid_contrast_mm=sub.m2_mm.mean()-expected))
    metrics=dict(lead=h,rule=rule,n_stations=len(np.unique(site)),training=int(fits.n_train.iloc[0]),
             testing=len(y),selected_lambda=pick,cv_fits=len(folds),final_fits=len(fits),
             max_abs_grad_cv=folds.gradient_inf.max(),max_abs_grad_final=fits.gradient_inf.max(),
             max_objective_gap=max(checks),max_gradient_probe_error=ge,rank_checks=len(result))
    return metrics,result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path);ap.add_argument('coverage',type=Path);ap.add_argument('metadata',type=Path)
    ap.add_argument('output',type=Path);ap.add_argument('--knmi',type=Path)
    args=ap.parse_args()
    prefix='joint_' if args.knmi else ''
    rules=['joint'] if args.knmi else [k for k in RULES if k!='joint']
    results=[audit(args.root,args.output,args.coverage,args.metadata,args.knmi,h,rule)
             for rule,h in product(rules,(24,48))]
    write(args.output/(prefix+'audit.csv'),[a for a,b in results])
    write(args.output/(prefix+'expectations.csv'),[r for a,b in results for r in b])
