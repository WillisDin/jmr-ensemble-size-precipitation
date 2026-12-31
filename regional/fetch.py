from pull import *
from collections import deque
import argparse, traceback
def run(assign,member_set,threads,folder,store='early'):
 root=Path(folder);root.mkdir(exist_ok=True,parents=True)
 missed=[];received=0;done=0;start=time.monotonic();jobs={};todo=deque();active={};pending={}
 def name(key):return root/f'{key[0]}_{key[1]}.npz'
 def add():
  if not assign:return
  key=assign.popleft();d,h=key
  jobs[pool.submit(tasks,obj(d,h,store),member_set)]=('head',key)
  pending[key]=0
 assign=deque(x for x in assign if not name(x).exists())
 n=len(assign);print('planned',n,member_set,threads,flush=True)
 with cf.ThreadPoolExecutor(threads) as pool:
  for k in range(10):add()
  while jobs or assign or todo:
   while len(pending)<max(12,4*threads//len(member_set)) and assign:add()
   while todo and len(jobs)<threads*2:
    key,t=todo.popleft();jobs[pool.submit(part,t)]=('block',key)
   if not jobs:continue
   for job in cf.wait(list(jobs),return_when=cf.FIRST_COMPLETED).done:
    mode,key=jobs.pop(job)
    try:
     if mode=='head':
      ts,gen,size=job.result();todo.extend((key,t) for t in ts);pending[key]=len(ts)
      active[key]=[np.full((len(member_set),len(I),len(J)),np.nan,'f4'),gen,size,0,False];continue
     rr,nbyte=job.result()
     for m,ix,v in rr:active[key][0][member_set.index(m)][ix]=v
     active[key][3]+=nbyte;received+=nbyte
    except Exception as ex:
     print('FAILED',key,mode,repr(ex)[:150],flush=True)
     if mode=='head':
      del pending[key];missed.append(key);continue
     active[key][4]=True
    pending[key]-=1
    if pending[key]==0:
     v,gen,size,qty,bad=active.pop(key);del pending[key]
     if bad or not np.isfinite(v).all():
      missed.append(key);print('MISSING',key,int(np.isnan(v).sum()),flush=True);continue
     tmp=name(key).with_suffix('.part')
     with tmp.open('wb') as f:np.savez(f,v=v,day=key[0].isoformat(),h=key[1],gen=gen,size=size,bytes=qty,member=np.array(member_set)+1,url='https://'+HOST+obj(*key,store),lat=LAT,lon=LON,access=dt.datetime.now(dt.timezone.utc).isoformat())
     tmp.rename(name(key));done+=1
     if done%10==0 or done<=3:print(dt.datetime.now().strftime('%T'),done,'of',n,key,round(received/1.e6,1),'MB',round(received/(time.monotonic()-start)/1e6,1),'MB/s',len(missed),'missed',flush=True)
 print('FINISH',done,len(missed),round(time.monotonic()-start,2),'s',flush=True)

if __name__=='__main__':
 start=dt.date(2019,1,1)
 bridge=[dt.date(2018,m,d) for m in range(1,13) for d in (1,15)]
 days=[start+4*i*D for i in range(366)]
 assert days[-1]==dt.date(2022,12,31)
 order=bridge[:3]+[d for k in range(4) for d in days[k::4]]+bridge[3:]
 run([(d,h) for d in order for h in [18,24,42,48]],list(range(50)),int(sys.argv[1]),sys.argv[2])
