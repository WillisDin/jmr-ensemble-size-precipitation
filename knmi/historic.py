"""Fetch historical coverage for additional RH-reporting station codes."""
from pathlib import Path
import argparse, datetime as dt, time
from fetch import get

CODES=(215,249,257,377)

def download(root):
    root=Path(root)
    root.mkdir(exist_ok=True,parents=True)
    for year in range(1997,2017):
        start=dt.date(year-1,12,31)
        end=dt.date(year,12,30)
        get(root/f'h{year}.txt', start,end,':'.join(map(str,CODES)),allow_empty=True)
        time.sleep(0.35)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',nargs='?',default='knmi/cache/hist')
    args=parser.parse_args()
    download(args.folder)
