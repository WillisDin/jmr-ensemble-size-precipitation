"""Retrieve the versioned DWD historical station files referenced in results/sources.csv."""
from pathlib import Path
import argparse, concurrent.futures, subprocess, csv, zipfile
URL='https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/precipitation/historical/'
HERE=Path(__file__).parent
def get(out,url):
    dest=out/url.split('/')[-1]
    if dest.is_file():
        with zipfile.ZipFile(dest) as z: assert z.testzip() is None
        return dest
    tmp=dest.with_suffix('.part')
    subprocess.run(['curl','-fsSL','--retry','3','--max-time','60','--retry-delay','3',url,'-o',str(tmp)],check=True)
    with zipfile.ZipFile(tmp)as z: assert z.testzip() is None
    tmp.rename(dest);print(dest.name,flush=True)
    return dest
def retrieve(out,urls):
    out.mkdir(exist_ok=True,parents=True)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda url:get(out,url),urls))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('destination',type=Path)
    a=p.parse_args()
    with (HERE/'results/sources.csv').open() as f: retrieve(a.destination,[r['url'] for r in csv.DictReader(f)])
