"""Compare two sets of event tables, including row order, text labels, missingness and scores."""
import sys
from pathlib import Path
import pandas as pd
a,b=map(Path,sys.argv[1:])
files=sorted(a.glob('*.csv'))
assert len(files)>=14
for f in files:
    x=pd.read_csv(f)
    y=pd.read_csv(b/f.name)
    pd.testing.assert_frame_equal(x,y,check_dtype=False,check_exact=False,rtol=1e-7,atol=1e-8)
    print(f.name,len(x))
