"""Retrieve KNMI hourly RH per calendar month. No model values are used."""
import argparse, subprocess, time
from pathlib import Path
import pandas as pd
BASE='https://daggegevens.knmi.nl/klimatologie/uurgegevens'
def get(path,start,end,codes,allow_empty=False):
    if path.is_file() and path.stat().st_size>1000:return
    addr=BASE+f'?stns={codes}&vars=RH&start={start:%Y%m%d}01&end={end:%Y%m%d}24'
    tmp=path.with_suffix('.download')
    for i in range(4):
        try:
            subprocess.run(['curl','-fLsS','--connect-timeout','15','--max-time','100',addr,'-o',str(tmp)],check=True)
            text=tmp.read_text()
            assert '# STN,YYYYMMDD,HH,' in text and 'Hourly precipitation' in text and (allow_empty or not text.strip().endswith("RH"))
            assert not path.exists()
            tmp.rename(path)
            print(path.name,len(text),flush=True)
            return
        except (AssertionError,subprocess.SubprocessError):
            if i==3:raise
            time.sleep(3*2**i)
def download(root):
    root=Path(root)
    root.mkdir(exist_ok=True,parents=True)
    for day in pd.date_range('2019-01-01','2023-01-01',freq='MS'):
        end=day+pd.offsets.MonthEnd(0) if day.year<2023 else day+pd.Timedelta(days=1)
        get(root/f'{day:%Y%m}.txt',day,end,'ALL')
        time.sleep(0.25)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',nargs='?',default='knmi/cache')
    args=parser.parse_args()
    download(args.folder)
