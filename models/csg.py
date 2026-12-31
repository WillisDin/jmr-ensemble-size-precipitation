"""Censored shifted gamma fit. Gamma shape uses symmetric numerical differentiation."""
import os
for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import gammaincc as Q, gammaln, expit
from scipy.optimize import minimize

COUNTRIES = ("austria", "belgium", "france", "germany", "netherlands")



def check(condition, message):
    if not condition:
        raise ValueError(message)


def positive(x):
    return np.logaddexp(0., x)


def predict(p, data):
    y, c, sn, cs, lm, ls, dry = data
    a, b, g, h = positive(p[[7, 8, 10, 11]])
    m = p[c] + p[5] * sn + p[6] * cs + a * lm - b * dry
    v = p[9] + g * lm + h * ls
    mu, var = positive(m) + 1e-6, positive(v) + 1e-6
    return mu**2 / var, var / mu, positive(p[12]) + 1e-6, expit(m), expit(v)


def crps(k, theta, d, y, nonzero, grad=False):
    # A(t) is the integrated gamma survival function above t, B its integrated square.
    # Score = y - 2[A(d)-A(d+y)] + B(d). Q(k+1,z) uses the recurrence.
    z = d / theta
    gl = gammaln(k + 1)
    q = Q(k, z)
    q1 = q + np.exp(k * np.log(z) - z - gl)
    mean = k * theta
    ratio = np.exp(gammaln(k + .5) - gl) / np.sqrt(np.pi)
    s = mean * (q1**2 - ratio * Q(2 * k + 1, 2 * z)) - d * q**2
    i = nonzero
    kd = k[i]
    obs = y[i]
    upper = d + obs
    end = upper / theta[i]
    qt = Q(kd, end)
    qt1 = qt + np.exp(kd * np.log(end) - end - gl[i])
    s[i] += obs - 2 * (mean[i] * (q1[i] - qt1) - d * q[i] + upper * qt)
    if not grad:
        return s
    # Derivative with respect to d. Euler homogeneity in (theta,d,y)
    # gives theta*dS/dtheta = S - d*dS/dd - y*dS/dy.
    gd = -q**2
    gd[i] += 2 * (q[i] - qt)
    gt = s - d * gd
    gt[i] -= obs * (1 - 2 * qt)
    return s, gd, gt


def loss(p, inputs, wet, penalty):
    y, c, sn, cs, lm, ls, dry = inputs
    k, theta, d, sm, sv = predict(p, inputs)
    score, gd, gt = crps(k, theta, d, y, wet, True)
    # Log-shape derivative by symmetric finite difference only.
    eps = 1e-5
    gk = (crps(k * (1 + eps), theta, d, y, wet) -
          crps(k * (1 - eps), theta, d, y, wet)) / (2 * eps)
    gm = (2 * gk - gt) * sm / (k * theta)
    gv = (gt - gk) * sv / (k * theta**2)
    g = np.r_[np.bincount(c, weights=gm, minlength=5), gm @ sn, gm @ cs, gm @ lm, -(gm @ dry),
              gv.sum(), gv @ lm, gv @ ls, gd.sum()] / len(y)
    g[[7, 8, 10, 11, 12]] *= expit(p[[7, 8, 10, 11, 12]])
    live = np.flatnonzero(np.bincount(c,minlength=5))
    dev = p[live] - p[live].mean()
    g[live] += 2 * penalty * dev / len(live)
    return score.mean() + penalty * (dev @ dev) / len(live), g



def inputs(x, y, u, country, phase):
    scale = np.maximum(1., u)
    return (y/scale, country, np.sin(phase), np.cos(phase),
            np.log1p(x.mean(axis=1)/scale), np.log1p(x.std(axis=1,ddof=1)/scale),
            np.mean(x <= 0, axis=1))


def read(root, h, test=False):
    """Return data in date, station, member order with unmodified observed zeros."""
    e = root / "evidence"
    k = (24,48).index(h)
    with np.load(e/'official_reforecast_coordinates.npz',allow_pickle=False) as f:
        check(f['step'][f['selected_step_indices']].tolist()==[24,48], "Check coordinate order")
        td = f['valid_time'][:,:,k].astype('datetime64[D]')
        use = (td>=np.datetime64('1997-01-01')) & (td<np.datetime64('2017-01-01'))
        order = np.argsort(td[use])
        dates = td[use][order]
        check(len(np.unique(dates)) == len(dates) == 4074, "Unexpected historical dates")
    parts=[]
    for c, name in enumerate(COUNTRIES):
        with np.load(e/(name+'_steps24_48.npz'),allow_pickle=False) as f:
            check(f['step_hours'].tolist()==[24,48], "Forecast steps")
            if test:
                initial = f['forecast_time_ns'].astype('datetime64[ns]').astype('datetime64[D]')
                check(np.array_equal(initial,np.arange(np.datetime64('2017-01-01'),np.datetime64('2019-01-01'))), "Unexpected test dates")
                dates=initial+np.timedelta64(h//24,'D')
                obs=f['forecast_obs_tp_m'][:,k,:]*1000.
                x=f['forecast_tp_m'][:,:,:,k].transpose(2,0,1)*1000.
            else:
                obs=f['reforecast_obs_tp_m'][:,:,k,:][use][order]*1000.
                x=f['reforecast_tp_m'][:,:,:,:,k].transpose(1,3,0,2)[use][order]*1000.
            check((x>-.1).all(), "Unexpected invalid members")
            parts.append((np.maximum(0.,x),obs,np.full(len(f['station_id']),c)))
    x,y,c=zip(*parts)
    return dates,np.concatenate(x,axis=1),np.concatenate(y,axis=1),np.concatenate(c)


def longest(raw):
    change=np.diff(np.r_[0,(raw==0).astype(int),0])
    return int(np.max(np.where(change==-1)[0]-np.where(change==1)[0],initial=0))


def limits(obs,train,rule):
    hist=np.where(train[:,None],obs,np.nan)
    return np.array([np.quantile(np.maximum(a[np.isfinite(a)],0),.95,method='median_unbiased')
                     if np.isfinite(a).any() and (rule!='screen' or longest(a)<300)
                     else np.nan for a in hist.T])


def split(data, mask, u, seed=0):
    dates,x,obs,country=data
    idx,site=np.where(mask[:,None] & np.isfinite(obs) & np.isfinite(u)[None,:])
    if seed:
        rng=np.random.default_rng(seed)
        subset=np.column_stack([np.zeros(len(dates),dtype=int),
            np.argsort(rng.random((len(dates),10)),axis=1)[:,:4]+1])
        xx=x[idx[:,None],site[:,None],subset[idx]]
    else:
        xx=x[idx,site]
    doy=(dates-dates.astype('datetime64[Y]').astype('datetime64[D]')).astype(int)+1
    return xx,np.maximum(obs[idx,site],0),u[site],country[site],(2*np.pi/365.25)*doy[idx],idx,site


def normalize(s):
    return inputs(*s[:5])


def short(data):
    # A small training-only sample defines the numerical starting point and scaling.
    pick=np.random.default_rng(1904).choice(len(data[0]),size=min(10000,len(data[0])),replace=False)
    return tuple(a[pick] for a in data)


def pilot(sub):
    start=np.zeros(13)
    start[7:9]=-.5
    start[9:]=[-.5,0,0,-1]
    fit=minimize(loss,start,args=(sub,np.flatnonzero(sub[0]),.1),method='L-BFGS-B',jac=True,
                 options=dict(maxiter=120,ftol=1e-9,gtol=5e-6,maxcor=20))
    check(np.isfinite(fit.fun),"Pilot failed")
    return fit.x


def curvature(p,sub):
    i=np.flatnonzero(sub[0])
    def g(x):
        return loss(x,sub,i,0.)[1]
    H=np.column_stack([(g(p+v)-g(p-v))/(2e-4) for v in np.eye(13)*1e-4])
    return (H+H.T)*.5


def solve(data,penalty,p,H,pooled=False):
    # Optimize via an invertible linear transformation, with fixed initial curvature
    # estimated on training rows only. The objective and gradient use all rows.
    R=np.eye(13)
    if pooled:
        R=np.zeros((13,9));R[:5,0]=1;R[5:,1:]=np.eye(8)
        p=p.copy();p[:5]=p[:5].mean()
    M=H.copy()
    live=np.flatnonzero(np.bincount(data[1],minlength=5))
    nc=len(live)
    M[np.ix_(live,live)]+=2*penalty*(np.eye(nc)-1/nc)/nc
    if nc<5 and not pooled:
        # Keep archived parameter positions for the four remaining intercepts.
        R=np.eye(13)[:,np.r_[live,np.arange(5,13)]]
        p=p.copy();p[np.setdiff1d(np.arange(5),live)]=0.

    ev,Q0=np.linalg.eigh(R.T@M@R)
    D=R@(Q0/np.sqrt(np.maximum(ev,2e-5)))
    wet=np.flatnonzero(data[0])
    def target(z):
        v,g=loss(p+D@z,data,wet,penalty)
        return v,D.T@g
    result=minimize(target,np.zeros(D.shape[1]),method='L-BFGS-B',jac=True,
                    options=dict(maxiter=160,maxcor=20,gtol=8e-7,ftol=1e-12,maxls=35))
    q=p+D@result.x
    gn=np.max(np.abs(np.linalg.solve((R.T@D).T, result.jac))) if not pooled else np.max(np.abs(R.T@loss(q,data,wet,penalty)[1]))
    check(result.success and np.isfinite(result.fun) and gn < 1e-5,
          f"Optimization status {result.message}, gradient {gn}")
    return q,dict(n_train=len(data[0]),objective=result.fun,iterations=result.nit,
                  n_eval=result.nfev,gradient_inf=gn,converged=bool(result.success))


def validate(p,data):
    k,t,d,_,_=predict(p,data)
    return crps(k,t,d,data[0],np.flatnonzero(data[0])).mean()


def historical(root,h,mask=None):
    if mask=='drop29':
        data=read(root,h)
        data[2][:,data[3]==1]=np.nan
        return data
    if isinstance(mask,tuple):
        if len(mask)==3:
            return joint_panel(root,h,mask[0],mask[2])
        return covered_panel(root,h,*mask)
    data=read(root,h)
    if mask is not None:
        dates,_,obs,country=data
        with Path(mask).open(encoding='utf-8-sig',newline='') as f:
            cut={int(r['station_id']):np.datetime64(r['mask_end_exclusive']) for r in csv.DictReader(f)
                 if r['mask_end_exclusive']}
        check(len(cut)==12, "Unexpected coverage list")
        with np.load(root/'evidence'/'official_reforecast_coordinates.npz',allow_pickle=False) as z:
            check(np.all(z['valid_time']==z['valid_time'].astype('datetime64[D]')), "Historical times not midnight")
        with np.load(root/'evidence'/'belgium_steps24_48.npz',allow_pickle=False) as z:
            matched=set()
            for j,st in zip(np.flatnonzero(country==1),z['station_id']):
                if int(st) in cut:
                    matched.add(int(st))
                    obs[dates<cut[int(st)],j]=np.nan
            check(matched==set(cut), "Missing metadata station")
    return data


def covered_panel(root,h,path,rule,test=False):
    import pandas as pd
    check(rule in ('report','explicit6'),'Bad record mask')
    dates,x,obs,country=read(root,h,test=test)
    coverage=pd.read_csv(path,parse_dates=['valid_time'])
    check(not coverage.duplicated(['station_id','valid_time']).any(), "Duplicate report keys")
    check(coverage['station_id'].nunique()==28, "Expected 28 matched sites")
    with np.load(root/'evidence'/'belgium_steps24_48.npz',allow_pickle=False) as z:
        station=z['station_id']
    check(set(station)-set(coverage.station_id)=={6590}, "Unexpected Belgian station codes")
    for j,st in zip(np.flatnonzero(country==1),station):
        if st==6590:
            continue
        selected=coverage[coverage.station_id==st]
        if rule=='explicit6':
            selected=selected[selected.precip_range==1]
        matched=np.isin(dates,selected.valid_time.to_numpy().astype('datetime64[D]'))
        obs[~matched,j]=np.nan
    return dates,x,obs,country


def joint_panel(root,h,path,knmi,test=False,counts=None):
    import pandas as pd
    dates,x,obs,country=covered_panel(root,h,path,'report',test=test)
    z=pd.read_csv(knmi,usecols=['station_id','valid_date','amount_mm'],parse_dates=['valid_date'])
    check(not z.duplicated(['station_id','valid_date']).any(), 'Duplicate KNMI keys')
    check(np.isfinite(z.amount_mm).all() and (z.amount_mm>=0).all(), 'Unexpected replacement')
    with np.load(root/'evidence/netherlands_steps24_48.npz',allow_pickle=False) as f:
        station=f['station_id']
    check(set(z.station_id).issubset(set(station)), 'Invalid Dutch station ID')
    available=z.pivot(index='valid_date',columns='station_id',values='amount_mm').reindex(
           index=pd.DatetimeIndex(dates),columns=station).to_numpy()
    cols=np.flatnonzero(country==4)
    old=obs[:,cols]
    keep=np.isfinite(old)&np.isfinite(available)
    if counts is not None:
        for i,st in enumerate(station):
            matched=keep[:,i]
            before=old[matched,i];after=available[matched,i]
            counts.append(dict(lead=h,period='test' if test else 'train',station_id=st,
                    available=int(np.isfinite(old[:,i]).sum()),matched=int(matched.sum()),
                    changed_raw=int(np.sum(np.abs(after-before)>1e-7)),
                    changed_clipped=int(np.sum(np.abs(after-np.maximum(0,before))>1e-7)),
                    mean_difference_mm=float(np.mean(after-np.maximum(0,before))) if matched.any() else ''))
    obs[:,cols]=np.where(keep,available,old)
    return dates,x,obs,country
