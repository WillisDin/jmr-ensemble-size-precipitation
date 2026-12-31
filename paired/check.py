"""Offline identities and cross-checks with archived inputs and the training comparison."""
from pathlib import Path
import numpy as np, pandas as pd
p=Path(__file__).resolve().parent
s=pd.read_csv(p/'results/skill.csv')
d=pd.read_csv(p/'results/dutch.csv')
a=pd.read_csv(p/'attribution.csv')
t=pd.read_csv(p.parent/'training/results/summary.csv').query("training=='frozen'").set_index('lead')
x=pd.read_csv(p.parent/'mechanism/decompose.csv').query("stratum=='all'").set_index('lead')
def close(x,y):
    np.testing.assert_allclose(x,y,rtol=1e-8,atol=3e-10)
assert len(s)==22 and len(a)==16 and len(d)==24
close(s.skill_pp,s.S11_pct-s.S51_pct)
close(s.skill_fixed_pp,-100*s.dL/s.R51)
close(s.skill_rawpart_pp,s.skill_pp-s.skill_fixed_pp)
close(s.skill_expected_pp,100*(s.L51/s.R51-s.L11/(s.R51+s.emp_expected)))
close(s.dL,s.L11-s.L51)
close(s.ratio,s.dL/s.emp_expected)
assert (s.skill_pp_lo>0).all() and (s.skill_fixed_pp_hi<0).all()
for h in (24,48):
    q=s[(s.lead==h)&(s.scheme=='weather7')].set_index('rule')
    assert len(q)==8
    for field,target in [('skill_pp','change_pp'),('skill_fixed_pp','change_fixed_pp'),('ratio','ratio'),('dL','dL_mm')]:
        for suffix in ('','_lo','_hi'):
            close(q.at['archived',field+suffix], t.at[h,target+suffix])
    z=a[a.lead==h].set_index('quantity')
    dl=q.at['archived','dL']
    close(z.loc[['spread','mean','dry'],'estimate'].sum(),dl)
    close(z.at['spread_fraction','estimate'],x.at[h,'spread']/dl)
    close(z.at['spread_minus_half','estimate'],x.at[h,'spread']-0.5*dl)
    assert z.at['spread_fraction','lo']<.5<z.at['spread_fraction','hi']
    for r in d[d.lead==h].itertuples():
        if pd.isna(r.dL):
            close(r.contrast,r.high_dL-r.low_dL)
            assert r.high_n+r.low_n==r.n
        else:
            close(r.dL,r.L11-r.L51)
print('Verified paired skill, spread allocation and Dutch group contrasts.')
