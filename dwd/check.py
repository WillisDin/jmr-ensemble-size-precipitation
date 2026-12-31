"""Offline checks of the German station selection, rain totals, thresholds and overlap."""
from pathlib import Path
import numpy as np
import pandas as pd

def verify(root=Path('.'),here=Path(__file__).resolve().parent):
    def read(name):
        return pd.read_csv(here/'results'/(name+'.csv'))
    a=read('selection').set_index('station_id')
    x=read('sites').set_index('station_id')
    m=read('sources').set_index('station_id')
    thresholds=pd.read_csv(Path(root)/'models/thresholds.csv').query("country=='germany' and rule=='original'")
    original=thresholds.query("used and lead==24").station_id
    inv=pd.read_csv(here/'inventory.csv').set_index('station_id')
    add=inv.loc[(~inv.index.isin(thresholds.station_id))&(inv['first']<=19970101)&(inv['last']>=20230102)&inv.lat.between(47.4,53.44)&inv.lon.between(6.5,14.9)]
    # A few historical station tables contain only the eligible sites. Use the full
    # original set from the threshold table when checking all candidate IDs.
    assert thresholds.station_id.nunique()==51 and len(original)==47 and len(add)==59
    assert set(a.index)==set(original)|set(add.index)
    assert m.index.equals(a.index) and x.index.equals(a[a.keep].index)
    assert all(url.endswith('/'+inv.at[i,'archive'])for i,url in m.url.items())
    assert len(x)==98 and (x.group=='new').sum()==51 and not a[a.keep].other_cell.any()
    assert (a.valid+a.absent+a.missing==2193*6).all() and (a.valid==a.formal+a.automatic).all()
    nearest=lambda x:np.ceil(4*x-.5)/4
    grid=read('grid')
    g=grid.query("country=='additional'").set_index('station_id')
    b=grid.query("country!='additional'")
    assert len(b)==116 and len(g)==51
    assert set(zip(g.lat_cell,g.lon_cell)).isdisjoint(zip(b.lat_cell,b.lon_cell))
    assert len(set(zip(g.lat_cell,g.lon_cell)))==50
    for key in ('lat','lon'):np.testing.assert_array_equal(g[key+'_cell'],nearest(x.loc[g.index,key]))
    for h in [24,48]:
        ref=thresholds[thresholds.lead.eq(h)].set_index('station_id')
        np.testing.assert_allclose(x.loc[original,'q95_'+str(h)],ref.loc[original,'q95_mm'],atol=1e-10,rtol=0)
    np.testing.assert_array_equal(a.keep,(a.group=='original')|((a['hist']>=.9*7305)&(a.test>=.9*2191)&(a.hist24>=.9*4074)&(a.hist48>=.9*4074)))
    if (here/'local/history.npz').is_file():
        z=np.load(here/'local/history.npz',allow_pickle=False)
        v=z['y_mm']
        assert v.shape==(7305+2193,106) and np.nanmin(v)>=0
        np.testing.assert_array_equal(z['dates'],np.arange(np.datetime64("1997-01-01"),np.datetime64("2023-01-03")))
        np.testing.assert_array_equal(z['station_id'],a.index)
        np.testing.assert_array_equal(np.isfinite(v[:7305]).sum(0),a['hist'])
        np.testing.assert_array_equal(np.isfinite(v[7305:-2]).sum(0),a.test)
        for h in [24,48]:
            days=z['indices'+str(h)]
            assert len(set(days))==4074 and days.min()>=0 and days.max()<7305
            vv=v[days]
            np.testing.assert_array_equal(np.isfinite(vv).sum(0),a['hist'+str(h)])
            u=np.nanquantile(vv,.95,method='median_unbiased',axis=0)
            np.testing.assert_allclose(u,a['q'+str(h)+'_dwd'],atol=1e-10,rtol=0)
            np.testing.assert_allclose(u[a.keep&(a.group=='new')],x.loc[x.group=='new','q95_'+str(h)],atol=1e-10,rtol=0)
        print('Checked German training thresholds against the two historical calendars.')
    if (here/'local/obs.npz').is_file():
        panel=np.load(here/'local/obs.npz',allow_pickle=False)
        np.testing.assert_array_equal(panel['station_id'],x.index)
        np.testing.assert_array_equal(panel['dates'],np.arange(np.datetime64("2017-01-01"),np.datetime64("2023-01-03")))
        obs=panel['y_mm'];auto=panel['y_auto_mm']
        assert obs.shape==auto.shape==(2193,98)
        if (here/'local/history.npz').is_file():np.testing.assert_array_equal(obs,v[7305:,a.keep])
        keep=np.isfinite(auto)
        np.testing.assert_array_equal(obs[keep],auto[keep])
        np.testing.assert_array_equal(keep.sum(0),a.loc[x.index,'automatic_cases'])
        affected=np.isfinite(obs)&~keep
        assert affected.sum()==8396
        np.testing.assert_array_equal(panel['dates'][affected.any(1)],np.arange(np.datetime64("2020-10-08"),np.datetime64("2021-01-02")))
        print('Checked DWD verification totals and the automatic-check sensitivity mask.')
    t=read('timing')
    r=read('overlap')
    for h,n in [(24,34144),(48,34143)]:
        q=t[t.lead.eq(h)].set_index('lag_h')
        assert set(q.index)=={-24,-6,-1,0,1,6,24}
        assert q.at[0,'exact']==q.at[0,'n_reference']==q.at[0,'n_dwd']==q.at[0,'n']==n
        assert q.at[0,'corr']>.99999 and q.drop(index=0)['corr'].max()<.92
        assert r[r.lead.eq(h)].n.sum()==n and r.mae_mm.max()<1e-5
    print('Checked DWD selection, source links, original thresholds, disjoint grid cells and timing diagnostics.')
if __name__=='__main__':verify()
