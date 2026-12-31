"""Check v6 analogue score summaries without original station data."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import argparse
from stats import summarize

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('root',nargs='?',type=Path,default=Path('.'))
    a.add_argument('--results',type=Path,default=Path(__file__).resolve().parent/'results')
    args=a.parse_args()
    summarize(args.root,args.results)
