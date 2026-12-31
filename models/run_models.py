#!/usr/bin/env python3
"""Run all historical re-estimation, held-out comparisons and verification steps in order."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path,help='Original benchmark input directory')
    parser.add_argument('qc',type=Path,help='Directory containing station_mask.csv and record_mask.csv.gz')
    parser.add_argument('output',type=Path,help='New results directory')
    parser.add_argument('--knmi',type=Path,help='Optional aligned knmi_replacement.csv.gz')
    parser.add_argument('--jobs',type=int,default=4,help='CPU workers for training and model scoring')
    args=parser.parse_args()
    root,out=args.root,args.output
    station=args.qc/'station_mask.csv'
    coverage=args.qc/'record_mask.csv.gz'
    if args.jobs<1:
        parser.error('Use a positive worker count.')
    inputs=[station,coverage,root/'evidence/official_reforecast_coordinates.npz',
            root/'inputs/outputs/models/step24_m2_summary.json',
            root/'results/step24_control10_subsets.json']
    if args.knmi:
        inputs.append(args.knmi)
    for path in inputs:
        if not path.is_file():
            parser.error(f'Missing input {path}')
    out.mkdir(parents=True,exist_ok=False)
    base=Path(__file__).resolve().parent
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    def run(task,*parts):
        print('Running',task,*map(str,parts),flush=True)
        subprocess.run([sys.executable,'-B',str(base/task),*map(str,parts)],check=True)
    jobs=['--jobs',args.jobs]
    run('thresholds.py',root,station,out)
    run('fit.py',root,out,*jobs)
    run('fit.py',root,out,*jobs,'--mask',station)
    run('score.py',root,out,*jobs)
    run('cross.py',root,station,out)
    run('thresholds.py',root,coverage,out,'--direct')
    run('fit.py',root,out,*jobs,'--reports',coverage)
    run('score.py',root,out,*jobs,'--reports',coverage)
    run('direct_cross.py',root,coverage,out)
    run('thresholds.py',root,station,out,'--drop29')
    run('fit.py',root,out,*jobs,'--drop29')
    run('score.py',root,out,*jobs,'--drop29')
    run('verify.py',root,coverage,station,out)
    run('summarize.py',out)
    if args.knmi:
        flags=['--knmi',args.knmi]
        run('thresholds.py',root,coverage,out,*flags)
        run('fit.py',root,out,*jobs,'--reports',coverage,*flags)
        run('score.py',root,out,*jobs,'--reports',coverage,*flags)
        run('joint_cross.py',root,coverage,args.knmi,out)
        run('verify.py',root,coverage,station,out,*flags)
        run('summarize.py',out,'--joint')
    print('Completed all requested models in',out)


if __name__=='__main__':
    main()
