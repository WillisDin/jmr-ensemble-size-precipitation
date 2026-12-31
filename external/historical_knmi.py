from pathlib import Path
from datetime import datetime,timedelta
import numpy as np,subprocess
p=Path('knmi');p.mkdir(exist_ok=True)
z=np.load('../package/inputs_local/evidence/netherlands_steps24_48.npz')
stns=':'.join(map(str,z['station_id']))
for y in range(1997,2018):
 for m in range(1,13):
  day=datetime(y,m,1);nextday=(day+timedelta(days=32)).replace(day=1);last=nextday-timedelta(days=1) if m!=12 else nextday+timedelta(days=1)
  out=p/f'{day:%Y%m}.txt'
  if out.exists() and out.stat().st_size>60000:continue
  u=f'https://daggegevens.knmi.nl/klimatologie/uurgegevens?stns={stns}&vars=RH&start={day:%Y%m%d}01&end={last:%Y%m%d}24'
  subprocess.run(['curl','-fLsS','--retry','2','--max-time','50',u,'-o',str(out)],check=True)
  import time;time.sleep(.25)
  print(out,out.stat().st_size,flush=True)
  if out.stat().st_size<60000:break
