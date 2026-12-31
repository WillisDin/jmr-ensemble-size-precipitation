"""Run from the bundled external/ directory. The original reference/ is read only."""
import os,sys,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
env=os.environ.copy()
for k in ['OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    env[k]='1'
inputs=['package/m2_replay.py','package/inputs_local/evidence/official_reforecast_coordinates.npz',
        'package/inputs_local/evidence/netherlands_steps24_48.npz','models/thresholds.csv',
        'models/direct_fits.csv','models/rmi_fits.csv']+[f'package/inputs_local/inputs/outputs/models/step{h}_m2_summary.json' for h in [24,48]]
for rel in inputs:
    if not (root.parent/rel).is_file():
        raise FileNotFoundError('Missing required sibling input '+rel)
if not (root/'stations.npz').exists() or not (root/'north_280.npz').exists():
    raise SystemExit('Rebuild the station and northern-cell inputs first. See external/README.md.')
for script in ('ingest.py','hourly.py','transfer.py','verify_transfer.py'):
    print('Running',script,flush=True)
    subprocess.run([sys.executable,'-B',script],cwd=root,env=env,check=True)
