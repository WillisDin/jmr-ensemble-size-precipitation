"""Paired assessment of forecasts with fixed and variable output size."""
from common import *
def compute(grids,ctrl):
    a=pd.read_csv(grids/'daily.csv',parse_dates=['init'])
    b=pd.read_csv(ctrl/'control_daily.csv',parse_dates=['init'])
    D=a.merge(b,on=['init','lead','n'],validate='one_to_one')
    assert len(D)==1460
    for i,j in [('emp51','raw_f'),('emp11','raw_r'),('adj51','adj_f'),('adj11','adj_r'),('expected_x','expected_y')]:
        np.testing.assert_allclose(D[i],D[j],rtol=0,atol=1e-9)
    rows=[]
    for h in (24,48):
        z=D[D.lead==h].sort_values('init').rename(columns={'csg51':'csg_f','csg11':'csg_r','a10051':'ana_f','a10011':'ana_r','expected_x':'expected'})
        assert z.n.sum()==84111
        lab=['n','raw_f','raw_r','adj_f','adj_r','expected','csg_f','csg_r','ana_f','ana_r','scale_f','scale_r','scaled_exp']
        mat=day_weights(pd.DatetimeIndex(z.init),7)@z[lab].to_numpy()
        scores=dict(all_metrics(mat,lab))
        for label,r in scores.items():
            r['full_minus_csg']=r['L_full']-scores['CSG']['L_full']
            r['delta_minus_csg']=r['delta']-scores['CSG']['delta']
            r['common_pct']=100*(1-r['L_11']/r['raw_full'])
            dR=r['raw_11']-r['raw_full'];assert np.min(dR)>0
            r['loss_fraction']=r['delta']/r['L_full']
            r['reference_fraction']=dR/r['raw_full']
            r['margin']=r['reference_fraction']-r['loss_fraction']
            assert np.array_equal(r['margin']>0,r['skill_pp']>0)
            r['ratio_sampled']=r['delta']/dR
            rows.append(dict(lead=h,method=label,**quantile(r)))
    return pd.DataFrame(rows)

if __name__=='__main__':
    grid,ctrl,out=map(Path,sys.argv[1:]);assert not out.exists()
    save(compute(grid,ctrl),out)
