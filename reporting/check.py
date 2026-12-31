"""Replay all reporting sensitivities from released aggregates, without SciPy or source grids."""
from stats import compute,sys,Path,np,pd

def equal(x,y,atol=1e-10):
    np.testing.assert_allclose(np.asarray(x,float),np.asarray(y,float),rtol=0,atol=atol)

def blocks(t):
    """Reconstruct intervals by direct indexing, independently of regional/common.py."""
    cols=['n','raw_f','raw_r','csg_f','csg_r','ana_f','ana_r','scale_f','scale_r','expected','scaled_exp']
    total=t[cols].sum().to_numpy()[None,:]
    boot=np.zeros((5000,len(cols)))
    rng=np.random.default_rng(20261027)
    for _,z in t.groupby(t.index.to_period('Q')):
        values=z[cols].to_numpy()
        n=len(values)
        starts=rng.integers(n,size=(5000,(n+6)//7))
        expanded=(starts[:,:,None]+np.arange(7))%n
        ix=expanded.reshape(5000,-1)[:,:n]
        boot+=values[ix].sum(1)
    a=np.vstack([total,boot])
    return pd.DataFrame(a/a[:,0:1],columns=cols)

def check(root,results):
    from local_effect import calculate
    local=calculate(root,results)
    pd.testing.assert_frame_equal(local,pd.read_csv(results/'scale_files.csv'),check_dtype=False,rtol=1e-10,atol=1e-10)
    a,b=compute(root,results)
    for value,filename in [(a,'summary.csv'),(b,'by_file.csv')]:
        pd.testing.assert_frame_equal(value,pd.read_csv(results/filename),check_dtype=False,rtol=1e-10,atol=1e-10)
    s=a.set_index(['lead','rule','method'])
    d=pd.read_csv(results/'file_daily.csv.gz',parse_dates=['init'])
    t=pd.read_csv(results/'training.csv')
    dr=pd.read_csv(results/'file_draws.csv.gz')
    assert len(d)==730*2*14 and not d.duplicated(['init','lead','rule','country']).any()
    assert len(dr)==100*2*14 and not dr.duplicated(['draw','lead','rule','country']).any()
    for frame in [d,dr]:
        keys=['lead','init' if 'init' in frame else 'draw','country']
        g=frame[frame.country!='belgium'].drop(columns='csg' if 'draw' in frame else ['csg_f','csg_r'])
        basis=g[g.rule=='archived'].set_index(keys).drop(columns='rule')
        for rule in ['drop29','report']:
            alt=g[g.rule==rule].set_index(keys).drop(columns='rule')
            pd.testing.assert_frame_equal(basis.sort_index(),alt.sort_index(),check_exact=True)
    m=pd.read_csv(root/'regional/europe/multipliers.csv').set_index(['lead','country']).sort_index()
    v=t[t.report==0].set_index(['lead','country']).sort_index()
    equal(m.scale,v.multiplier);equal(v.n_train,m.n)
    equal(t.multiplier,t.sum_observed/t.sum_forecast)
    c=pd.read_csv(root/'regional/europe/comparison.csv').set_index(['lead','method'])
    p=pd.read_csv(root/'paired/results/skill.csv').query("scheme=='weather7'").set_index(['lead','rule'])
    g=pd.read_csv(root/'regional/europe/control_daily.csv',parse_dates=['init'])
    ea=pd.read_csv(root/'alternative/results/daily.csv',parse_dates=['init'])
    for (h,rule),sub in d.groupby(['lead','rule']):
        panel=sub.drop(columns=['country','rule','lead']).groupby('init').sum()
        assert len(panel)==730 and np.array_equal(panel.index,pd.date_range('2017-01-01',periods=730))
        z=blocks(panel)
        paired=dr[(dr.lead==h)&(dr.rule==rule)].groupby('draw')[['n','csg','analog','scaled','raw']].sum()
        assert (paired.n==panel.n.sum()).all()
        if rule=='archived':
            av=ea[ea.lead==h].set_index('init').sort_index()
            gv=g[g.lead==h].set_index('init').sort_index()
            for x,y in [('n','n'),('ana_f','a10051'),('ana_r','a10011'),('csg_f','csg51'),('csg_r','csg11')]:
                equal(panel[x],av[y],atol=2e-9)
            for name in ['raw_f','raw_r','scale_f','scale_r','adj_f','adj_r','expected','scaled_exp']:
                equal(panel[name],gv[name],atol=2e-9)
            adv=pd.read_csv(root/'alternative/results/draws.csv').query("lead==@h and draw>=0").sort_values('draw')
            sdv=pd.read_csv(root/'regional/europe/control_draws.csv').query("lead==@h").sort_values('draw')
            for name,ref in [('raw',adv.emp),('csg',adv.csg),('analog',adv.a100),('scaled',sdv.scaled)]:
                equal(paired[name]/paired.n,ref)
        else:
            prefix='direct_' if rule=='report' else 'drop29_'
            ref=pd.read_csv(root/f'models/{prefix}subsets.csv').query(
                "lead==@h and rule==@rule and design=='original_unrestricted' and sample=='all'").sort_values('draw')
            # Older refit code multiplied float32 forecasts by 1000 before promotion.
            equal(paired.csg/paired.n,ref.m2_mm,atol=1e-7)
            equal(paired.raw/paired.n,ref.raw_emp_mm,atol=1e-7)
        for method,k in [('CSG','csg'),('Analog','ana'),('Scaled','scale')]:
            row=s.loc[h,rule,method]
            assert row.n==panel.n.sum()==p.loc[h,rule]['n']
            if rule=='archived':
                for q in ['L_full','L_11','delta','skill_pp','fixed_pp','D']:
                    for suffix in ['','_lo','_hi']:equal(row[q+suffix],c.loc[h,method][q+suffix])
            if k=='csg':
                base=p.loc[h,rule]
                equal([row.L_full,row.L_11,row.raw_full,row.raw_11],[base.L51,base.L11,base.R51,base.R11],atol=1e-7)
                equal([row.skill_pp,row.fixed_pp],[base.skill_pp,base.skill_fixed_pp],atol=1e-4)
            lf,lr=z[k+'_f'],z[k+'_r']
            skill=100*(1-lf/z.raw_f)
            shift=100*(1-lr/z.raw_r)-skill
            fixed=100*(1-lr/z.raw_f)-skill
            form=dict(L_full=lf,L_11=lr,delta=lr-lf,skill_pp=shift,fixed_pp=fixed,
                      same_exact_raw=100*(1-lr/(z.raw_f+z.expected))-skill,
                      delta_vs_csg=(lr-lf)-(z.csg_r-z.csg_f))
            if k=='scale':
                form['expected_input_skill_pp']=100*(1-(lf+z.scaled_exp)/(z.raw_f+z.expected))-skill
            for name,v in form.items():
                equal([row[name],row[name+'_lo'],row[name+'_hi']],[v.iloc[0],*np.percentile(v.iloc[1:],[2.5,97.5])])
    print('Reporting sensitivities verified. Rebuilt 18 paired rows and checked the intervals independently.')

if __name__=='__main__':
    check(Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve(),
          Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).resolve().parent/'results')
