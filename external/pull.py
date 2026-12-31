"""Read Netherlands, all assigned Zarr elements via validated HTTP byte ranges.
Archive-specific Blosc v1 LZ4, byte shuffling. Retains the decoded slab in native float32."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from codec import *
from pathlib import Path
codes={"main":"2016-2024-1440x721.zarr","early":"2018-2022-1440x721.zarr"}
import datetime as dt,time,threading,sys,http.client,random,json,concurrent.futures as cf
TLS=threading.local(); HOST='storage.googleapis.com'
D=dt.timedelta(days=1)
def days(y):
 a=dt.date(y,9,29);end=dt.date(y+1,5,1)
 return [a+i*D for i in range((end-a).days)]
def obj(d,h,name):
 yr=int(codes[name][:4]);step=int((d-dt.date(yr,1,1)).days*2)
 return f'/weatherbench2/datasets/ifs_ens/{codes[name]}/total_precipitation/{step}.0.{h//6}.0.0'
def fetch(path,left,right,gen='',tries=5):
 for i in range(tries):
  try:
   if not getattr(TLS,'conn',None):TLS.conn=http.client.HTTPSConnection(HOST,timeout=32)
   TLS.conn.request('GET',path+('?generation='+gen if gen else ''),headers={'Range':f'bytes={left}-{right-1}','Accept-Encoding':'identity','User-Agent':'Ensemble-precipitation-research/1.0'})
   resp=TLS.conn.getresponse()
   if resp.status==404:raise FileNotFoundError(path)
   if resp.status!=206:raise ValueError(resp.status)
   g=resp.getheader('x-goog-generation')
   cr=resp.getheader('Content-Range')
   assert (not gen or gen==g) and cr.startswith(f'bytes {left}-{right-1}/') and int(resp.getheader('Content-Length'))==right-left
   b=resp.read(right-left+1);assert len(b)==right-left
   return b,g,int(cr.split('/')[1])
  except Exception as ex:
   if getattr(TLS,'conn',None):TLS.conn.close()
   TLS.conn=None
   if i==tries-1 or isinstance(ex,FileNotFoundError):raise
   time.sleep((5 if str(ex) in ['429','503'] else 0)+min(10,2**i)+random.random())
# Dutch station bounding box plus grid margins
I=np.arange(562,576);J=np.arange(13,31)
LAT=I*.25-90;LON=J*.25
assert LAT[0]==50.5 and LAT[-1]==53.75
def tasks(path,members):
 b,gen,size=fetch(path,0,2048)
 n,s,z,t,fl,off=head(b)
 assert n==207648000 and z==size and s==524288 and t==4 and fl==33 and len(off)==397
 assert off.min()==1604 and len(set(off))==len(off)
 end=dict(zip(sorted(off),sorted(off)[1:]+[z]));out=[]
 for m in members:
  start=(m*721+I[0])*1440+J[0];stop=(m*721+I[-1])*1440+J[-1]+1
  k=start*4//s;r=(stop-1)*4//s
  p=[]
  for b in range(k,r+1):
   st=int(off[b]);en=int(end[st]);left=max(b*s//4,start);right=min((b+1)*s//4,stop)
   if not any(left < (m*721+i)*1440+J[-1]+1 and right>(m*721+i)*1440+J[0] for i in I):continue
   p.append((st,en,b))
  if len(p)==2 and p[0][1]==p[1][0]:
   out.append((path,gen,m,p))
  else:
   out.extend([(path,gen,m,[x]) for x in p])
 return out,gen,size
def part(task):
 path,g,m,parts=task
 a=parts[0][0];e=parts[-1][1];b,gen,z=fetch(path,a,e,g)
 r=[]
 for l,h,k in parts:
  v=block(memoryview(b)[l-a:h-a],524288,4,33).ravel().view('<f4')
  xx=(m*721+I[:,None])*1440+J[None,:]-k*131072
  idx=np.where((xx>=0)&(xx<len(v)))
  r.append((m,idx,v[xx[idx]]))
 return r,len(b)
