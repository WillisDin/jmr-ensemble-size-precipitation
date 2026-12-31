"""Reproduce the local checks from the archived inputs. All results go in a new directory."""
import sys,subprocess
from pathlib import Path
base=Path(__file__).resolve().parent
dest=Path(sys.argv[1] if len(sys.argv)>1 else 'new_run').resolve()
if dest.exists():raise SystemExit('Please choose a new output directory.')
root=base/'inputs_local'
def run(name,*args):
    subprocess.run([sys.executable,str(base/(name+'.py')),str(root),*map(str,args)],check=True)
run('tests',dest)
for name in ['raw_design_expectations','m2_replay','m2_precision_check']:
    run(name,'--out',dest/(name+'.csv'))
run('influence',dest/'unrestricted.csv')
run('refit',dest/'zero_runs.csv','--out',dest/'refit.csv')
run('reduced',dest)
print('Completed local checks in',dest)
