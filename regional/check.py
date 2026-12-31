"""Independent offline replay of the paired data summaries in Tables 2 and 4."""
from summarize import *
from extract import BRIDGE,HOURS,sites
from european import compute
from pandas.testing import assert_frame_equal as equal
def same(frame,p):
    a=pd.read_csv(p)
    for k in ("omit_high","omit_low"):
        if k in frame:frame[k]=frame[k].astype(str)
    equal(frame.reset_index(drop=True),a,check_dtype=False,check_exact=False,atol=2e-10,rtol=1e-8)
def verify(root):
    here=root/'regional'
    tab=sites(root)
    same(tab,here/'results/stations.csv')
    f=pd.read_csv(here/'results/sources.csv',parse_dates=['day'])
    assert len(f)==1560 and not f.duplicated(['day','h']).any()
    assert set(f.day)==set(BRIDGE.append(DATES)) and set(f.h)==set(HOURS)
    full=compute(root/'alternative/results',here/'europe')
    same(full,here/'europe/comparison.csv')
    from boundary import calculate
    from mc import mc
    same(mc(root),here/"inference/mc.csv")
    same(calculate(here/"scores"),here/"inference/boundary.csv")
    data=[];ranges=[]
    for lead in [24,48]:
        a=pd.read_csv(here/f'scores/case{lead}.csv.gz',parse_dates=['init'])
        assert set(a.init)==set(DATES) and set(a.station)==set(tab.index)
        assert (a.group.to_numpy()==tab.group.to_numpy()[a.station.to_numpy()]).all()
        rows,leave=analyse(a,lead)
        for row in rows:
            if row['sample'] in ['extra_years','extra_new']:
                subset=a[a.init.dt.year!=2021]
                if row['sample']=='extra_new':subset=subset[subset.group=='newDE']
                assert row['n']==len(subset) and row['runs']==subset.init.nunique()==275
                assert row['stations']==subset.station.nunique()
                assert abs(row['fixed_pp']+100*row['delta']/row['raw_full'])<1e-12
        data+=rows;ranges+=leave
    same(pd.DataFrame(data),here/'inference/summary.csv')
    same(pd.DataFrame(ranges),here/'inference/leave_one.csv')
    print('Replayed Table 2,',len(data),'regional contrasts and',len(ranges),'omission checks.')
if __name__=='__main__':verify(Path('.').resolve())
