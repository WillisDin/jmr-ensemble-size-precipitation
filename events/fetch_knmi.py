"""Get official hourly Dutch station observations from KNMI for two 48 h windows."""
import subprocess,sys
from pathlib import Path
out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True)
for a,b in [('20170112','20170113'),('20180809','20180810')]:
    target=out/f'knmi_{b}_48h.txt'
    if target.exists():continue
    u=f'https://www.daggegevens.knmi.nl/klimatologie/uurgegevens?start={a}01&end={b}24&vars=RH:T:P:DD:FH:WW&stns=ALL'
    s=subprocess.run(['curl','-fsSL','--retry','2','--max-time','40',u],check=True,capture_output=True).stdout
    assert b'STN,YYYYMMDD,HH' in s
    target.write_bytes(s)
