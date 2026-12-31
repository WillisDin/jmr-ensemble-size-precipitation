"""Conditional Monte Carlo standard errors. The weather sample and model are fixed."""
from common import *
def mc(root):
    here=root/'regional';out=[]
    d=pd.read_csv(root/'alternative/results/draws.csv').query('draw>=0')
    s=pd.read_csv(here/'europe/control_draws.csv')
    e=d.merge(s,on=['lead','draw'],validate='one_to_one').rename(columns={'emp':'raw','a100':'analog'})
    np.testing.assert_allclose(e.raw,e.raw_emp,atol=1e-12,rtol=0)
    e['sample']='Europe'
    a=pd.read_csv(here/'scores/subgroup_draws.csv')
    f=pd.read_csv(here/'europe/comparison.csv');f['sample']='Europe'
    b=pd.read_csv(here/'inference/summary.csv').query("block==4 and scheme=='dates'")
    ref=pd.concat([f,b]).set_index(['sample','lead','method'])
    for (sample,h),q in pd.concat([e,a]).groupby(['sample','lead']):
        assert len(q)==100 and set(q.draw)==set(range(100))
        R=q.raw;v=R.mean()
        for label in ('CSG','Analog','Scaled'):
            row=ref.loc[sample,h,label]
            L=q[label.lower()]
            np.testing.assert_allclose([v,L.mean()],[row.raw_11,row.L_11],rtol=0,atol=2e-12)
            influence=-100*(L-L.mean()*R/v)/v
            assert abs(influence.mean())<1e-10
            # The full-size terms have no member-selection variance.
            out.append(dict(sample=sample,lead=h,method=label,mc_loss_mm=L.std(ddof=1)/10,
                       mc_skill_pp=influence.std(ddof=1)/10,mc_fixed_pp=100*L.std(ddof=1)/(10*row.raw_full),
                       skill_change_pp=row.skill_pp,delta=row.delta))
    return pd.DataFrame(out)
if __name__=='__main__':
    path=Path(sys.argv[2]);assert not path.exists()
    save(mc(Path(sys.argv[1])),path)
