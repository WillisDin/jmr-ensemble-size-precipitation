"""Same-station verification for two adjacent six-hour windows of the same run."""
import csv,sys,json
import numpy as np
import csg

def compare(root,archive,fit,write):
    sys.path.insert(0,str(root/'package'))
    import m2_replay
    _,_,obs,_,ids=archive(True)
    u42=csg.limits(obs[:,:,0],np.ones(len(obs),bool),'original')
    with (root/'models/thresholds.csv').open() as f:
        q=sorted([r for r in csv.DictReader(f) if r['lead']=='48' and r['rule']=='original'],key=lambda r:int(r['index']))
    assert np.array_equal(ids,[int(r['station_id']) for r in q])
    u48=np.array([float(r['q95_mm'] or 'nan') for r in q])
    assert np.array_equal(np.isfinite(u42),np.isfinite(u48)) and np.isfinite(u42).sum()==116
    day,x,y,c,keys=archive(False)
    assert np.array_equal(keys,ids)
    use=(np.isfinite(u42)[None,:] & (c==4)[None,:] & np.isfinite(y).all(axis=-1))
    assert (np.isfinite(y[:,:,0]) & np.isfinite(u42)).sum()==84094
    d,s=np.where(use)
    assert len(s)==20094 and len(set(d))==730
    p42=np.array([float(fit['p'+str(i)]) for i in range(13)])
    p48=np.array(json.loads((root/'package/inputs_local/inputs/outputs/models/step48_m2_summary.json').read_text())['final_fit']['params'])
    days=day[:,1].astype('datetime64[D]')
    with (root/'events/results/dutch_dates_per_lead.csv').open() as f:
        checks={row['date']:row for row in csv.DictReader(f) if row['lead']=='48'}
    counts=np.bincount(d)
    def mean(z):
        return np.bincount(d,weights=z)/counts
    D=[]
    def score(i,u,p):
        Y=np.maximum(y[d,s,i],0)
        X=x[d,s,:,i]
        dates=day[:,i].astype('datetime64[D]')
        doy=(dates-dates.astype('datetime64[Y]').astype('datetime64[D]')).astype(int)+1
        phi=doy[d]*2*np.pi/365.25
        alpha=p[c[s]]+p[5]*np.sin(phi)+p[6]*np.cos(phi)
        r=np.maximum(1,u[s])
        L=m2_replay.evaluate(X,Y,u[s],r,alpha,p,tail_only=True)
        k,t,b,_,_=csg.predict(p,csg.inputs(X,Y,u[s],c[s],phi))
        excess=np.maximum(Y-u[s],0)
        H=b+u[s]/r
        replay=csg.crps(k,t/H,1,excess/(r*H),np.flatnonzero(excess))*H*r
        np.testing.assert_allclose(L,replay,rtol=0,atol=1e-11)
        z=np.sort(np.maximum(X-u[s,None],0),axis=1)
        j=np.arange(1,51)
        R=np.mean(np.abs(z-excess[:,None]),axis=1)-np.sum(np.diff(z,axis=1)*(j*(51-j)),axis=1)/(51*50)
        D.append(mean(L-R))
        return dict(obs=mean(Y),ens=mean(X.mean(axis=1)),model=mean(L),raw=mean(R),D=D[-1])
    results=[score(0,u42,p42),score(1,u48,p48)]
    for field,a in {'obs_prev':results[0]['obs'],'obs_target':results[1]['obs'],'ens_prev':results[0]['ens'],'ens_target':results[1]['ens'],'delta_mm':D[1],'n':counts}.items():
        ref=np.array([float(checks[str(date)][field]) for date in days])
        print('check',field,np.max(np.abs(a-ref)))
        np.testing.assert_allclose(a,ref,rtol=0,atol=1e-7)
    rows=[]
    for date in ['2017-01-13','2018-08-10','2018-08-11']:
        k=np.flatnonzero(days==np.datetime64(date)).item()
        row=dict(valid_midnight_utc=date,n=counts[k])
        for h,values in zip([42,48],results):
            row.update({f'{field}{h}_mm':vals[k] for field,vals in values.items()})
        row['D_equal_window_mean_mm']=(D[0][k]+D[1][k])/2
        print('case',row,flush=True)
        rows.append(row)
    write('cases.csv',rows)
    write('thresholds.csv',[dict(station_id=ids[i],q42_mm=u42[i],q48_mm=u48[i]) for i in np.flatnonzero(np.isfinite(u42))])
    obs,ens=[[r[k] for r in results] for k in ('obs','ens')]
    include=(sum(obs)>=3)&(sum(ens)>=3)
    assert include.sum()==54
    late=include & (obs[0]>obs[1]+1e-8) & (ens[0]<ens[1]-1e-8)
    assert late.sum()==5
    early=include & (obs[1]>obs[0]+1e-8) & (ens[1]<ens[0]-1e-8)
    assert early.sum()==8
    groups=[]
    for label,mask in [('all',np.ones(len(days),bool)),('selected',include),('late',late),('late_no_Aug10',late & (days!=np.datetime64('2018-08-10'))),('early',early)]:
        vals=[np.average(z[mask],weights=counts[mask]) for z in D]
        groups.append(dict(group=label,dates=mask.sum(),station_dates=counts[mask].sum(),D42_mm=vals[0],D48_mm=vals[1],D_equal_window_mean_mm=np.mean(vals)))
    write('groups.csv',groups)
