"""Report-screen sensitivity. Run from the archive root after restoring forecast
inputs. Print paired CSG loss changes in mm and week-by-site bootstrap intervals.
"""
from pathlib import Path
import csv
import json
import sys
root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
import score as sc
from score import np, pd

def estimate(h,rule):
    src = root.parent / 'package' / 'inputs_local'
    if rule == 'report':
        panel = sc.covered_panel(src,h,root.parent / 'qc' / 'tables' / 'record_mask.csv.gz',rule,test=True)
        prefix = 'direct_'
    else:
        assert rule == 'original'
        panel = sc.read(src,h,test=True)
        prefix = ''
    tab = pd.read_csv(root / (prefix+'thresholds.csv'))
    thresholds = tab[(tab.lead == h) & (tab.rule == rule)].sort_values('index').q95_mm.to_numpy()
    s = sc.split(panel, np.ones(len(panel[0]), bool), thresholds)
    x,y,u,c,w,idx,site = s
    dates = panel[0][idx]
    p = sc.parameters(root,h,rule)['M2',0]
    baseline = sc.score(p,sc.normalize(s),u,True)
    draws = json.loads((src / 'results' / f'step{h}_original_unrestricted_subsets.json').read_text())
    assert len(draws)==100
    boot = sc.Boot(s, panel[0])
    masks = {'all':np.ones(len(y),bool),
             'omit_Aug10_11':(dates<np.datetime64('2018-08-10')) | (dates>np.datetime64('2018-08-11'))}
    total = np.zeros_like(baseline)
    check = pd.read_csv(root / (prefix+'subsets.csv'))
    check = check[(check.lead==h)&(check.rule==rule)&(check.design=='original_unrestricted')]
    for j,draw in enumerate(draws):
        val = sc.score(p, sc.inputs(x[:,draw],y,u,c,w),u,True)
        for label,keep in masks.items():
            ref = check[(check.draw==j)&(check['sample']==label)].m2_mm.item()
            assert abs(val[keep].mean()-ref)<1.e-10
        total += val
    delta = total / len(draws) - baseline
    for label,keep in masks.items():
        lo,hi = boot.interval(delta, keep)
        yield [h,rule,label,int(keep.sum()),baseline[keep].mean(),total[keep].mean()/len(draws),
               delta[keep].mean(),lo,hi]

if __name__ == '__main__':
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['lead','rule','sample','n','loss51','mean_loss11','change','lo','hi'])
    for lead in (24,48):
        for rule in ('original','report'):
            writer.writerows(estimate(lead,rule))
