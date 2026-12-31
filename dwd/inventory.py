"""Summarise a DWD historical listing and station registry."""
from pathlib import Path
from sys import argv
import re, csv

def build(listing,registry,out):
    reader=Path(registry).read_text('latin-1').splitlines()[2:]
    meta={int(row[0]):row for row in [s.split() for s in reader if s.strip()]}
    raw=Path(listing).read_text()
    pattern=r'href="(stundenwerte_RR_(\d+)_(\d+)_(\d+)_hist.zip)'
    rows=sorted((int(i),a,b,n) for n,i,a,b in re.findall(pattern,raw))
    assert len(rows)==len({x[0]for x in rows})
    with Path(out).open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['station_id','first','last','lat','lon','archive'])
        for i,a,b,n in rows:
            row=meta[i]
            w.writerow([i,a,b,row[4],row[5],n])
if __name__=='__main__':build(*argv[1:])
