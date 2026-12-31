"""Fetch only required Zarr arrays from the EUPPBench stations Zenodo ZIP.
Usage: python fetch_station.py CACHE [--tail central.zip] [--extra-only]
Cache may be empty. A saved ZIP tail file is optional. No extraction of external paths.
"""
import argparse,io,subprocess,zipfile,struct,binascii,zlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
URL='https://zenodo.org/records/7708362/files/EUPPBench-stations.zip'
SIZE=18324361137
def http(a,b):
    n=b-a+1
    dat=subprocess.run(['curl','-fsSL','--retry','3','--max-time','120','--max-filesize',str(n),'-r',f'{a}-{b}',URL],capture_output=True,check=True).stdout
    assert len(dat)==n
    return dat
class Tail(io.BytesIO):
    def __init__(self,data):
        super().__init__(data)
        self.base=SIZE-len(data)
    def seek(self,p,w=0):return super().seek(p-self.base if w==0 else p,w)+self.base
    def tell(self):return super().tell()+self.base
def download(fs):
    a=fs[0].header_offset;b=fs[-1].header_offset+fs[-1].compress_size+512
    dat=http(a,b)
    for f in fs:
        i=f.header_offset-a
        assert dat[i:i+4]==b'PK\x03\x04'
        l1,l2=struct.unpack_from('<HH',dat,i+26)
        assert dat[i+30:i+30+l1].decode()==f.filename
        start=i+30+l1+l2; obj=dat[start:start+f.compress_size]
        if f.compress_type==8:obj=zlib.decompress(obj,-15)
        assert len(obj)==f.file_size and binascii.crc32(obj)==f.CRC
        dest=root/f.filename;dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('xb') as h:h.write(obj)
    print(fs[0].filename,len(dat),flush=True)
p=argparse.ArgumentParser()
p.add_argument('cache',type=Path);p.add_argument('--tail',type=Path)
p.add_argument('--extra-only',action='store_true');args=p.parse_args()
root=args.cache
z=zipfile.ZipFile(Tail(args.tail.read_bytes() if args.tail else http(SIZE-20000000,SIZE-1)))
want={}
for co in ['austria','belgium','france','germany','netherlands']:
    for kind in ['ensemble_forecasts','forecasts_observations']:
        numeric=['number'] if kind=='ensemble_forecasts' else []
        if not args.extra_only:
            want[f'stations_{kind}_surface_postprocessed_{co}.zarr']=['station_id','step','time','tp6']+numeric+(['valid_time'] if kind=='ensemble_forecasts' else [])
        if co in ['belgium','netherlands']:
            var=['tcwv','model_latitude','model_longitude'] if kind=='ensemble_forecasts' else ['t2m']
            want[f'stations_{kind}_surface_{co}.zarr']=['station_id','step','time']+numeric+var
files=[]
for f in z.infolist():
    parts=f.filename.split('/')
    if len(parts)!=3 or parts[1] not in want.get(parts[0],[]) or not parts[2] or parts[2] in ('.','..'):continue
    if (root/f.filename).exists():continue
    files.append(f)
groups=[]
for f in sorted(files,key=lambda s:s.header_offset):
    if not groups or f.header_offset-groups[-1][-1].header_offset-groups[-1][-1].compress_size>150000 or f.header_offset+f.compress_size-groups[-1][0].header_offset>14000000:
        groups.append([])
    groups[-1].append(f)
with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(download,groups))
