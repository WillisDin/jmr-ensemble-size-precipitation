"""Remove any cross-lead date overlap with the previous European and Dutch samples."""
from common import *
def calculate(folder):
    a=pd.read_csv(folder/'case24.csv.gz',parse_dates=['init'])
    sub=a.loc[a.init.dt.year!=2021]
    previous=pd.date_range('2017-01-01','2018-12-31').union(pd.date_range('2021-01-01','2021-12-31'))
    old=(previous+pd.Timedelta(days=1)).union(previous+pd.Timedelta(days=2))
    use=~(sub.init+pd.Timedelta(days=1)).isin(old)
    assert set(sub.init[~use].dt.strftime('%Y-%m-%d'))=={'2019-01-01','2022-01-01'}
    assert not (sub.init+pd.Timedelta(days=2)).isin(old).any()
    z=sub[use]
    lab=list(z.columns)[5:]
    return pd.DataFrame([dict(lead=24,runs=z.init.nunique(),n=len(z),method=label,**{k:v.item() for k,v in row.items()}) for label,row in all_metrics(z[lab].sum().values[None,:],lab)])
if __name__=='__main__':
    source=Path(sys.argv[1]);dest=Path(sys.argv[2])
    assert not dest.exists()
    save(calculate(source),dest)
