"""Minimal lower-bound sensitivity from official station-series metadata, without consulting scores or rainfall. 
Keep earliest record for a code including superseded locations. Do not mask internal gaps. 
"""
import pandas as pd
from pathlib import Path
home=Path(__file__).resolve().parent
def mask(f):
    sy=pd.read_csv(f/'synop_station.csv', parse_dates=['date_begin','date_end'])
    aw=pd.read_csv(f/'aws_station.csv', parse_dates=['date_begin','date_end'])
    out=[]
    for code in sorted(set(sy.code).union(aw.code)):
        if code not in range(6400,6500) or code==6446:continue
        sp=sy[sy.code==code].sort_values('date_begin')
        ap=aw[aw.code==code].sort_values('date_begin')
        s=sp.date_begin.min();a=ap.date_begin.min()
        both=pd.concat([sp,ap],ignore_index=True)
        lo=both.date_begin.min()
        assert both.date_end.isna().any() # all active
        out.append(dict(station_id=code,name=sp.name.iloc[-1],synop_begin=s,aws_begin=a,first_available=lo,mask_end_exclusive=lo if lo>pd.Timestamp('1997-01-01') else pd.NaT,reason='pre_series_only' if lo>pd.Timestamp('1997-01-01') else 'keep',synop_segments=len(sp)))
    out.append(dict(station_id=6590,name='Luxembourg',reason='outside_RMI_keep'))
    return pd.DataFrame(out).sort_values('station_id')
if __name__=='__main__':
    t=mask(home/'data')
    t.to_csv(home/'station_mask.csv',index=False,date_format='%Y-%m-%dT%H:%M:%S')
    print(t.to_string(index=False))
