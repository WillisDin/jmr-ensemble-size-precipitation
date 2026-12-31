"""Lightweight numerical checks using supplied results only. Run from the root."""
from pathlib import Path
import pandas as pd, numpy as np
from elements import t
def load(x):return pd.read_csv(x)
A=load('package/tables/unrestricted.csv')
R=load('package/tables/raw_design_expectations.csv')
M=pd.concat([load('models/'+p+'overview.csv') for p in ('','joint_')])
D=load('mechanism/decompose.csv')
U=load('mechanism/size.csv')
E=load('external/reference/scores.csv')
assert all(len(v)==7 for _,v in M.groupby('lead')) and len(M)==14
for h in [24,48]:
    a=A[A.lead==h];u=U[U.lead==h]
    x=a[a.removed=='none'].iloc[0];assert x.retained==84111
    w=a[a.removed=='episode'];assert len(w)==116 and w.mean_shift.min()>0
    assert w[w.start=='2018-08-10'].iloc[0].opposite_to_full==0
    f=D[(D.lead==h)&(D.stratum=='all')].iloc[0]
    assert abs(f.CSG-f['mean']-f.zero-f.spread)<1e-12
    r=R[(R.lead_h==h)&(R.design=='original_unrestricted')].iloc[0]
    assert abs(r.delta_adjusted_mm)<1e-13
    assert abs(f.CSG-r.archive_minus_exact_adjusted_mm-x.mean_shift)<1e-9
    assert np.allclose(x.mean_shift,u[(u.n==11)&(u.metric=='d_adj')].change,rtol=0,atol=1e-9)
    assert np.all(M[M.lead==h].residual_twcrps_lo>0)
    e=E[(E.lead==h)&(E.fit=='frozen')&(E.archive=='WB2021')&(E['mode']=='plan')].set_index('metric')
    assert e.loc['CSG','n']==10213 and e.loc['CSG','low']>0
    assert abs(e.loc['Dadj','change']-e.loc['CSG','change']+e.loc['RAWadj','change'])<1e-10
    print(h,'h | CSG loss increment, D increment, Dutch 2021 CSG increment (mm)', f.CSG,x.mean_shift,e.loc['CSG','change'])
assert list(M[M.lead==48].unrestricted_all_flips)==[99,69,70,84,86,52,85]
assert list(M[M.lead==48].unrestricted_omit_flips)==[0,100,100,100,100,99,100]
import csv
from io import StringIO

def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.reader(file))

expected = {"Table_" + k + ".csv" for k in ("1", "2", "3", "4", "S1", "S2", "S3", "S4", "S5", "S6", "S7")}
reference = Path("article_tables")
assert {p.name for p in reference.glob("*.csv")} == expected
compiled = {}
total = 0
for title, head, rows, _, _ in t.values():
    name = title.split(".")[0].replace(" ", "_") + ".csv"
    assert name in expected and name not in compiled, name
    buffer = StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(head)
    writer.writerows(rows)
    buffer.seek(0)
    cells = list(csv.reader(buffer))
    assert cells == read_rows(reference / name), f"Reference mismatch in {name}"
    total += sum(map(len, cells))
    compiled[name] = buffer.getvalue()
assert set(compiled) == expected and total == 671

output = Path("rebuilt_tables")
if not output.exists():
    output.mkdir()
    for name, text in compiled.items():
        with (output / name).open("x", encoding="utf-8-sig", newline="") as out:
            out.write(text)
assert {p.name for p in output.glob("*.csv")} == expected, "Unexpected or missing rebuilt CSVs"
for name in sorted(expected):
    assert read_rows(output / name) == read_rows(reference / name), f"Stale output in {name}"
print(f"Numerical checks passed. All {total} header and body cells match in eleven tables.")

# Direct comparison, Section 3.4
checks = load('models/report_loss.csv')
assert len(checks)==8
for row in checks.itertuples():
    prefix = 'direct_' if row.rule=='report' else ''
    runs = load('models/'+prefix+'subsets.csv')
    ref = load('models/'+prefix+'contrasts.csv')
    key = 'M2_vs_adjusted' + ('' if row.sample=='all' else '_omit_Aug10_11')
    full = ref[(ref.rule==row.rule)&(ref.lead==row.lead)&(ref.contrast==key)&(ref.score=='twcrps')]
    draws = runs[(runs.rule==row.rule)&(runs.lead==row.lead)&(runs.design=='original_unrestricted')&(runs['sample']==row.sample)]
    assert len(draws)==100 and full.n.item()==row.n
    assert abs(row.loss51-full.first_mm.item())<1.e-10
    assert abs(row.mean_loss11-draws.m2_mm.mean())<1.e-10
    assert abs(row.change-row.mean_loss11+row.loss51)<1.e-10 and 0<row.lo<row.change<row.hi
    print('CSG 11 minus 51 (mm)',row.lead,row.rule,row.sample,round(row.change,6))
for lead in (24,48):
    parts = D[D.lead==lead].set_index('stratum')
    fraction = (parts.n*parts.CSG).loc['exceed'] / (parts.n*parts.CSG).loc['all']
    assert round(100*fraction,1)=={24:86.6,48:83.0}[lead]
# The two historical fits use exactly the same 2021 Dutch draws (Section 3.5).
def dutch_48(df):
    return df[(df.archive=='WB2021')&(df.lead==48)&(df['mode']=='plan')]
est = dutch_48(E).set_index(['fit','metric'])
draws = dutch_48(load('external/reference/draw_stats.csv'))
risks = []
for label in ['frozen','report']:
    subset = draws[draws.fit==label].set_index('draw').sort_index()
    assert subset.index.tolist()==list(range(100))
    increases = subset.loss > est.loc[(label,'CSG'),'full']
    reversed_order = subset.D_adjusted * est.loc[(label,'Dadj'),'full'] < 0
    assert increases.sum()==90 and reversed_order.sum()==(2 if label=='frozen' else 93)
    risks.append(increases)
    print('2021 Dutch +48 h',label,'loss increases',increases.sum(),'reversals',reversed_order.sum())
assert (risks[0]&risks[1]).sum()==89
# Signs of the ensemble mean errors on the two illustrated station maps.
stations = load('events/results/target_station.csv')
for (date,lead), frame in stations[stations.country=='netherlands'].groupby(['date','lead']):
    positives = (frame.ens_mean_mm>frame.obs_mm).sum()
    assert positives=={('2017-01-13',24):1,('2017-01-13',48):1,('2018-08-10',24):15,('2018-08-10',48):28}[(date,lead)]
    assert (frame.ens_mean_mm==frame.obs_mm).sum()==0

# Check the supplemental threshold changes and weather sensitivity summaries.
from rank.check_counts import verify as verify_weather
verify_weather()
tcut=load('extra/thresholds.csv')
assert len(tcut)==8 and len(tcut.drop_duplicates(['lead','cut']))==8
assert np.allclose(tcut.csg_reduced-tcut.csg_full,tcut.csg_shift,rtol=0,atol=1e-10)
assert np.allclose(tcut.csg_shift-tcut.adjusted_raw_shift,tcut.D_shift,rtol=0,atol=1e-10)
assert (tcut.csg_lo>0).all() and (tcut.csg_lo<tcut.csg_shift).all() and (tcut.csg_shift<tcut.csg_hi).all()
assert (tcut.above_strict>=tcut.above_tol_1em9).all()
for h in (24,48):
    a=tcut[tcut.lead==h].set_index('cut')
    assert a.loc[['local95','0','5','10'],'reversals'].tolist()==([0,0,1,9] if h==24 else [99,0,98,41])
    assert abs(a.at['local95','csg_shift']-D[(D.lead==h)&(D.stratum=='all')].CSG.item())<1.e-9
    assert np.isclose(a.at['0','csg_full'],load('package/inputs_local/results/model_scores.csv').query("lead==@h and model=='M2'").crps_mm.item(),rtol=0,atol=1e-9)
ties=load('extra/ties.csv')
assert ties.exceeds.tolist()==[3682,3664,3758,3736] and ties.episodes.tolist()==[116,117,116,115]
assert ties.jan_flips.tolist()==[0,0,63,63] and ties.aug_flips.sum()==0
assert (ties.aug_start=='2018-08-10').all() and (ties.aug_end=='2018-08-11').all()
print('Verified tie counts, key windows and reversal counts.')
print('Verified all eight alternate-threshold and reference rows.')
from matched.check import verify as verify_matched
verify_matched()
ratio=load('extra/ratios.csv')
assert len(ratio)==14 and (ratio.emp_reversals==0).all()
assert np.allclose(ratio.ratio,ratio.csg_change/ratio.expected_emp_change,rtol=0,atol=1e-10)
assert np.allclose(ratio.adj_full+ratio.csg_change,ratio.adj_centered,rtol=0,atol=1e-10)
assert (ratio.lo>0).all() and (ratio.hi<1).all()
for z in ratio.itertuples():
    if z.archive=='EUPP1718':
        a=U[(U.lead==z.lead)&(U.n==z.m)].set_index('metric')
        exp,adj,loss,rev=a.at['emp','full'],a.at['adj','full'],a.at['csg','change'],a.at['d_emp','flips']
    else:
        a=E[(E.lead==z.lead)&(E.fit==z.fit)&(E.archive==z.archive)&(E['mode']=='plan')].set_index('metric')
        exp,adj,loss,rev=a.at['RAWemp','full'],a.at['RAWadj','full'],a.at['CSG','change'],a.at['Demp','reverse']
    assert abs(z.expected_emp_change-(exp-adj)*(z.N/z.m-1))<1.e-10
    assert rev==0 and abs(z.csg_change-loss)<1.e-10
near=load('belgium/results/matched.csv').query("neighbor==1 and code1==0 and group=='missing' and require_positive==0").set_index("period").loc[['train','verify']]
assert near.n.tolist()==[7106,844]
np.testing.assert_allclose(near.missing_rate,[.2746974388,.3720379147],atol=1e-8)
np.testing.assert_allclose(near.zero_rate,[.05478729519,.06070771155],atol=1e-8)
a=load('window/groups.csv').set_index("group").loc['selected']
assert a.dates==54 and a.station_dates==1484 and abs(a.D42_mm-.03431)<.000005 and abs(a.D48_mm+.03681)<.000005
assert len(load('window/validation.csv'))==20 and load('window/validation.csv').converged.all()
assert load('window/final.csv').penalty.item()==.01 and load('window/final.csv').converged.item()
q=load('window/cases.csv')
for h in (42,48):
    assert np.allclose(q['model%d_mm'%h]-q['raw%d_mm'%h],q['D%d_mm'%h],rtol=0,atol=1e-12)
print('Verified the paired ratio, empirical signs, Belgian match and adjacent-window scores.')
for h,values in [(24,[2.69,4.48]),(48,[1.43,3.86])]:
    tab=U[(U.lead==h)&(U.n==11)].set_index('metric')
    skill=[100*(1-tab.at['csg',k]/tab.at['emp',k]) for k in ('full','mean')]
    assert np.round(skill,2).tolist()==values
    print('Empirical-reference skill, %.2f%% to %.2f%% at +%d h' % (*skill,h))

# Run each added module in its own interpreter to keep the replay independent.
import subprocess, sys
for folder in ['baseline','training','paired','regimes','spread','duration','alternative','knmi','dwd','regional','issuance','support','reporting','independent','year7','weather7','points','analog7']:
    subprocess.run([sys.executable,'-B',folder+'/check.py'],check=True)
print('All eighteen additional checks passed.')
