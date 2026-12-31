"""Recreate public verification data in a fresh destination.
Use Python plus curl and pandas. Retain only metadata and selected weather columns.
"""
import subprocess,sys,io,time
import pandas as pd
from pathlib import Path
from urllib.parse import urlencode
root=Path(sys.argv[1]);root.mkdir(exist_ok=True,parents=True)
def get(url):
    r=subprocess.run(['curl','--fail','--silent','--show-error','--max-time','160','--connect-timeout','20','-L',url],check=True,capture_output=True)
    if b'<!DOCTYPE html>' in r.stdout[:100]: raise ValueError('Stopping, no CSV returned. See RMI FAQ on request quotas.')
    return io.BytesIO(r.stdout)
base='https://opendata.meteo.be/service/ows?service=wfs&version=2.0.0&request=GetFeature&typenames='
if sys.argv[2]=='metadata':
    for n in ['aws','synop']:
        dest=root/(n+'_station.csv')
        if not dest.exists():
            response=get(f'{base}{n}:{n}_station&outputformat=csv')
            meta=pd.read_csv(response)
            assert 6438 in set(meta.code)
            dest.write_bytes(response.getvalue())
    m=pd.read_csv(get('https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv'),dtype=str)
    m[m.USAF.isin([f'{i:05d}0' for i in list(range(6400,6500))+[6590]])].to_csv(root/'noaa_history.csv',index=False)
if sys.argv[2]=='rmi':
    for year in list(range(1997,2019))+[2019]:
        target=root/f'rmi_{year}.csv.gz'
        if target.exists():continue
        stop=f"{year+1}-01-01" if year<2019 else '2019-01-03'
        clause=f"timestamp >= {year}-01-01T00:00:00Z AND timestamp < {stop}T00:00:00Z AND dateFormat('HH',timestamp)='00'"
        url=base+'synop:synop_data&outputformat=csv&propertyName=code,timestamp,precip_quantity,precip_range,temp&'+urlencode({'CQL_FILTER':clause})
        d=pd.read_csv(get(url),usecols=['code','timestamp','precip_quantity','precip_range','temp'])
        assert d.timestamp.str[11:].eq('00:00:00').all() and d.timestamp.nunique()==(pd.Timestamp(stop)-pd.Timestamp(f'{year}-01-01')).days
        assert len(d)<100000
        d.sort_values(['code','timestamp']).to_csv(target,index=False,compression='gzip')
        print(year,len(d),d.duplicated(['code','timestamp']).sum(),flush=True)
        time.sleep(3)
if sys.argv[2]=='noaa':
    for year in [2005,2015,2002,2018,2000,1997,2017]:
        for code in [6476,6490,6450,6590,6465]:
            if year==1997 and code!=6450:continue
            if year==2017 and code!=6476:continue
            target=root/f'noaa_{year}_{code}.csv.gz'
            if target.exists():continue
            url=f'https://noaa-global-hourly-pds.s3.amazonaws.com/{year}/{code:05d}099999.csv'
            try:
                d=pd.read_csv(get(url),dtype=str)
                d=d[d.DATE.str[11:].isin(['00:00:00','06:00:00','12:00:00','18:00:00'])]
                cols=['STATION','DATE','LATITUDE','LONGITUDE','REPORT_TYPE','TMP','AA1','AA2','AA3','AA4']
                assert d.STATION.nunique()==1 and d.STATION.iat[0]==f'{code:05d}099999'
                d.reindex(columns=cols).to_csv(target,index=False,compression='gzip')
                print(year,code,len(d),flush=True)
            except Exception as e:raise RuntimeError(f'NOAA ISD {year}, {code} unavailable') from e
            time.sleep(3)
