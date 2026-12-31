"""Recheck the common baseline, analytical reference and reporting contrasts."""
from common_start import Path,pd,np,score,ci,calculate,reindex_boot
def check(root,more):
    f=calculate(more)
    pd.testing.assert_frame_equal(f,pd.read_csv(more/'independent/common_start.csv'),atol=1e-10,rtol=1e-9,check_dtype=False)
    print('Common 100-outcome starting scores and paired differences matched.')
    P=pd.read_csv(more/'reporting/results/file_daily.csv.gz',parse_dates=['init'])
    A=pd.read_csv(more/'reporting/results/summary.csv').set_index(['rule','lead','method'])
    F=pd.read_csv(more/'support/point.csv').set_index(['sample','lead','method'])
    B=pd.read_csv(more/'reporting/results/scale_files.csv').set_index(['rule','lead','country'])
    allchecks=[]
    def compare(y,ref,var):
        est=ci(y)
        vals=[ref[var+x] for x in ('','_lo','_hi')]
        allchecks.append(max(abs(est-np.array(vals))))
        np.testing.assert_allclose(est,vals,rtol=0,atol=1e-10)
    def aggregate(panel,length):
        return reindex_boot(panel.groupby('init').sum(numeric_only=True),length)
    def panel_check(d,rule,h,sample):
        agg=aggregate(d,7 if rule else 4)
        for method,k in [('Analog','ana'),('Scaled','scale'),('CSG','csg')]:
            qref=F.loc[sample,h,method]
            x=agg[k+'_f'];y=agg[k+'_r'];n=agg.n
            ref=agg.raw_f;ref11=agg.raw_r
            u=score(x,ref)
            v=score(y,ref11)
            if rule:
                q=A.loc[rule,h,method]
                compare(v-u,q,'skill_pp')
                compare(score(y,ref)-u,q,'fixed_pp')
                compare((y-x)/n,q,'delta')
                compare((x-agg.adj_f)/n,q,'D')
            if not rule or rule=='archived':
                compare(v-u,qref,'sampled')
                compare(score(y,ref+agg.expected)-u,qref,'exact_ref_only')
                est=agg.scale_f+agg.scaled_exp if k=='scale' else y
                compare(score(est,ref+agg.expected)-u,qref,'exact_available')
            if rule=='archived' and k=='scale':
                assert (x/n>0).all()
    for (rule,h),d in P.groupby(['rule','lead']):
        panel_check(d,rule,h,'Europe')
        if rule!='drop29':
            for country,E in d.groupby('country'):
                if rule=='report' and country!='belgium':continue
                agg=aggregate(E,7)
                compare(score(agg.scale_r,agg.raw_r)-score(agg.scale_f,agg.raw_f),B.loc[rule,h,country],'skill_pp')
    for h in [24,48]:
        raw=pd.read_csv(root/f'regional/scores/case{h}.csv.gz',parse_dates=['init'])
        raw=raw[raw.init.dt.year!=2021]
        for sample,g in [('extra_years',raw),('extra_new',raw[raw.group=='newDE'])]:
            panel_check(g,None,h,sample)
    print(f'Checked {len(allchecks)} additional paired intervals and point estimates. Maximum difference {max(allchecks):.2g}.')
if __name__=='__main__':
    import sys
    check(Path(sys.argv[1]) if len(sys.argv)>1 else Path('.'),Path(sys.argv[2]) if len(sys.argv)>2 else Path('.'))
