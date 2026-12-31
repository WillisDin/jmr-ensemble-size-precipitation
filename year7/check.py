"""Recompute annual regional contrasts from the archived station scores."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REG = HERE.parent / 'regional'
sys.path.insert(0, str(REG))
from common import all_metrics, day_weights, quantile
from extract import DATES

YEARS = [2019, 2020, 2022]
TARGETS = ('delta', 'ratio', 'skill_pp', 'fixed_pp', 'D')
COLS = [k+s for k in TARGETS for s in ('','_lo','_hi')]


def recompute():
    records = []
    influence = []
    ref = pd.read_csv(REG/'inference/summary.csv')
    ref = ref[(ref.scheme=='dates') & (ref.block==4)].set_index(['lead','sample','method'])
    for h in (24,48):
        df = pd.read_csv(REG/f'scores/case{h}.csv.gz',parse_dates=['init'])
        assert not df.duplicated(['station','init']).any()
        assert df.n.eq(1).all() and df.lead.eq(h).all()
        labels = df.columns[5:].tolist()
        assert labels[0]=='n'
        daily = df.groupby('init')[labels].sum().reindex(DATES,fill_value=0)
        assert daily.n.sum()==len(df)
        for year in YEARS:
            x = daily[daily.index.year==year]
            for b in (2,4,7):
                weighted = day_weights(x.index,b) @ x.to_numpy()
                for model, raw in all_metrics(weighted, labels):
                    vals = quantile({k:raw[k] for k in TARGETS})
                    if b==4:
                        baseline = ref.loc[(h,str(year),model),COLS]
                        np.testing.assert_allclose([vals[k] for k in COLS],baseline.to_numpy(float),rtol=0,atol=2e-11)
                    records.append(dict(lead=h,year=year,method=model,block=b,
                                        runs=len(x),n=int(x.n.sum()),**vals))
        if h==24:
            selected = daily[daily.index.year.isin(YEARS)]
            assert len(selected)==275
            total = selected.sum().to_numpy()
            reduced = total - selected.to_numpy()
            values = dict(all_metrics(np.vstack([total,reduced]),labels))['CSG']['D']
            np.testing.assert_allclose(values[0],ref.loc[(h,'extra_years','CSG'),'D'],rtol=0,atol=1.e-12)
            leave = pd.read_csv(REG/'inference/leave_one.csv').query(
                "lead==24 and sample=='extra_years' and method=='CSG' and metric=='D'").iloc[0]
            np.testing.assert_allclose([values[1:].min(),values[1:].max()],
                                       [leave.low,leave.high],rtol=0,atol=1.e-12)
            for i,date in enumerate(selected.index):
                influence.append(dict(lead=h,omitted_start=str(date.date()),omitted_n=int(selected.n.iloc[i]),
                                      D_all=values[0],D_omitted=values[i+1],change=values[i+1]-values[0]))
    return {'annual.csv':pd.DataFrame(records),
            'influence.csv':pd.DataFrame(influence).sort_values('change',key=abs,ascending=False).reset_index(drop=True)}


if __name__=='__main__':
    output = recompute()
    if len(sys.argv)==2:
        out = Path(sys.argv[1])
        out.mkdir(parents=True,exist_ok=False)
        for name,tab in output.items():
            tab.to_csv(out/name,index=False,float_format='%.15g')
    else:
        assert len(sys.argv)==1
        for name,tab in output.items():
            pd.testing.assert_frame_equal(tab,pd.read_csv(HERE/name),rtol=0,atol=2.e-11)
        print('Verified 54 annual block estimates and 275 single-start omissions.')
