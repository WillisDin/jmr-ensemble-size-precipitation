"""Create public coverage flags, independent of EUPPBench rainfall. Missing day/station => no report.
Use only within the 28 RMI-covered codes, leaving all other sites unchanged.
"""
from pathlib import Path
import pandas as pd
def records(data):
    t=pd.concat([pd.read_csv(data/f'rmi_{y}.csv.gz',parse_dates=['timestamp']) for y in range(1997,2020)],ignore_index=True)
    t=t[(t.code!=6446)&t.code.between(6400,6499)]
    assert t.code.nunique()==28 and not t.duplicated(['timestamp','code']).any()
    return t
def create(data):
    t=records(data)
    return t.loc[t.precip_quantity.notna(),['code','timestamp','precip_range']].sort_values(['code','timestamp']).rename(columns={'code':'station_id','timestamp':'valid_time'}).reset_index(drop=True)
if __name__=='__main__':
    home=Path(__file__).resolve().parent
    t=create(home/'data')
    t.to_csv(home/'record_mask.csv.gz',index=False,date_format='%Y-%m-%d',compression='gzip')
    print(t.groupby('station_id').size().to_string())
