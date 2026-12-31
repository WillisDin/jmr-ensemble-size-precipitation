from pathlib import Path
import pandas as pd,numpy as np
def read(x):return Path(x+'.txt').read_text().strip()
def num(x):return f'{1000*x:.3f}'.replace('-','−')
def span(x,y):return '['+num(x)+', '+num(y)+']'
def ci(x):return span(x.base_twcrps_lo,x.base_twcrps_hi)
t={}
def table(tag,title,headers,rows,note,widths):
    t[tag]=(title,headers,rows,note,widths)
    assert len(headers)==len(widths) and all(len(row)==len(headers) for row in rows),tag
m=pd.read_csv('package/inputs_local/results/model_scores.csv')
data=[]
for h in [24,48]:
 for model,label in [('RAW adjusted','Adjusted raw'),('RAW empirical','Empirical raw'),('M2','CSG'),('POOLED','Pooled CSG'),('CLIM','Climatology')]:
    a=m[(m.lead==h)&(m.model==model)].iloc[0];data.append([str(h),label,*[f'{v:.6f}' for v in [a.twcrps_mm,a.crps_mm,a.brier]]])
table('T1','Table 1. Scores of the 51-member forecasts and historical climatology over 84,111 station–dates at each lead',['Lead (h)','Forecast','twCRPS (mm)','CRPS (mm)','Brier score'],data,'Values follow Table II of Lin et al. (2026). Lower scores are better. The Brier score is for local exceedance. The adjusted raw entry applies a finite-member correction to all three scores. The pooled regression has a common intercept. Climatology uses historical observations within 30 calendar days of the target day of year, with circular wraparound.',[12,25,23,21,19])
def band(z,key,n=2,m=1):
    vs=[format(m*z[key+s],'.'+str(n)+'f').replace('-','−') for s in ('','_lo','_hi')]
    return vs[0]+'\n['+vs[1]+', '+vs[2]+']'
data=[]
ep=pd.read_csv('regional/europe/comparison.csv')
tr=pd.read_csv('training/results/summary.csv')
for hour in [24,48]:
    for label in ['CSG','Analog','Scaled']:
        z=ep[(ep.lead==hour)&(ep.method==label)].iloc[0]
        data.append([str(hour),label,num(z.L_full),band(z,'delta',3,1000),band(z,'ratio',1,100),band(z,'skill_pp'),band(z,'fixed_pp')])
table('TS','Table 2. Upper-tail loss and changes in skill when reducing the ensemble from 51 to 11',['Lead (h)','Method','Full loss','Loss change','Ratio (%)','Same size','Fixed 51'],data,'Losses are in 10⁻³ mm. Scaled denotes memberwise scaling. Ratio divides the loss change by the exact expected increase for the empirical ensemble. The final columns show skill changes in percentage points against the same-size and original empirical forecasts. Brackets give paired 95% intervals from seven-day blocks with sites and models fixed.',[8,12,10,18,15,17,20])
b=pd.concat([pd.read_csv('models/'+x+'overview.csv') for x in ['', 'joint_']]).drop_duplicates(['lead','rule'])
names={'original':'Original refit','screen':'No long runs','rmi':'Coverage start','report':'Report available','explicit6':'Six-hour code','drop29':'File omitted','joint':'Joint check'}
a=b[b.lead==48]
s=pd.read_csv('paired/results/skill.csv').query("scheme=='weather7'").set_index(['rule','lead'])
data=[]
for z in a.itertuples():
    v=[names[z.rule]]
    for h in (24,48):
        j=s.loc[(z.rule,h)]
        v.extend([num(j.dL),num(j.emp_expected),f'{100*j.ratio:.1f}'])
    v.extend([str(z.unrestricted_all_flips),str(z.unrestricted_omit_flips)])
    data.append(v)
table('T2','Table 3. Increases in loss from 51 to 11 members under alternative observation rules',['Rule','CSG 24','Raw 24','Ratio 24','CSG 48','Raw 48','Ratio 48','All','Omit'],data,'The numbers in the headings give lead times in hours. CSG and Raw give the mean regression increase and expected empirical increase in 10⁻³ mm. Ratio is their quotient in percent. All and Omit count reversals against the adjusted raw score in 100 draws at +48 h before and after excluding 10–11 August 2018. Each row uses its own historical refit.',[23,11,11,10,11,11,10,6,7])
reg=pd.read_csv('regional/inference/summary.csv').query("scheme=='dates' and block==4")
data=[]
for tag,region in [('extra_years','All'),('extra_new','New')]:
    for hour in [24,48]:
        for name in ['CSG','Analog','Scaled']:
            z=reg[(reg.lead==hour)&(reg['sample']==tag)&(reg.method==name)].iloc[0]
            data.append([region,str(hour),name,num(z.L_full),band(z,'delta',3,1000),band(z,'skill_pp'),band(z,'fixed_pp',3)])
table('T3','Table 4. Upper-tail loss and changes in skill from 50 to 11 perturbations in 2019, 2020 and 2022',['Sites','Lead (h)','Method','Full loss','Loss change','Same size','Fixed 50'],data,'All denotes 126 stations and New the 51 additional German sites within that network. Losses are in 10⁻³ mm. The last two columns give skill changes in percentage points against the same-size and full empirical forecasts. Brackets give 95% intervals from paired four-run blocks with sites fixed.',[8,8,12,11,20,19,22])
r=pd.read_csv('package/tables/raw_design_expectations.csv');a=pd.read_csv('package/inputs_local/results/member_subset_scores.csv');data=[]
for h in [24,48]:
 for d,name in [('original_unrestricted','Uniform'),('control10','Control + 10'),('perturbed11','Perturbed only'),('control5pairs','Control + 5 pairs')]:
    z=r[(r.lead_h==h)&(r.design==d)].iloc[0];g=a[(a.lead==h)&(a.design==d)]
    data.append([str(h),name,num(z.delta_adjusted_mm),num(z.delta_empirical_mm),num(g.m2.mean()-m[(m.lead==h)&(m.model=='M2')].twcrps_mm.iloc[0]),num(g.difference_adjusted.mean()),str((g.difference_adjusted>0).sum())])
table('SRAW','Table S1. Changes from 51 to 11 members under four sampling designs (10⁻³ mm)',['Lead (h)','Design','Raw adj.','Raw emp.','CSG','D at 11','Reversals'],data,'Raw columns give exact expected changes in adjusted and empirical loss. CSG gives the simulated mean change in processor loss. The last two columns show mean CSG minus adjusted raw and opposite rankings in 100 draws, using the original fit.',[10,25,12,12,12,13,16])
s=pd.read_csv('mechanism/spatial.csv');data=[]
for h in [24,48]:
 for k,lab in [('D','Full difference'),('CSG','CSG loss change'),('adj','Adjusted D change'),('emp','Empirical D change')]:
    q=s[(s.lead==h)&(s.metric==k)]
    data.append([str(h),lab,num(q['mean'].iloc[0]),span(q.lo.min(),q.lo.max()),span(q.hi.min(),q.hi.max())])
table('S1','Table S2. Sensitivity to resampling spatial blocks and weeks (10⁻³ mm)',['Lead (h)','Quantity','Mean','Lower endpoints','Upper endpoints'],data,'Each endpoint column gives the minimum and maximum across eight paired 95% intervals. Changes compare 11 with 51 members, using uniform subsets. The full difference uses adjusted raw.',[10,26,13,25,26])
s=pd.read_csv('mechanism/decompose.csv')
table('S2','Table S3. Allocation of the change in CSG loss from 51 to 11 members (10⁻³ mm)',['Lead (h)','Observed class','Cases','Mean input','Spread','Dry fraction','Total'],[[str(z.lead),{'all':'All','nonexceed':'At or below','exceed':'Above'}[z.stratum],f'{z.n:,}',num(z['mean']),num(z.spread),num(z.zero),num(z.CSG)] for _,z in s.iterrows() if z.stratum in ('all','exceed','nonexceed')],'The observed classes use the local verification threshold. The last column is subset minus full-input loss. Individual contributions can be negative. Rounding accounts for minor differences in the sums.',[10,20,14,14,14,14,14])
data=[]
for _,z in b.iterrows():
    data.append([str(z.lead),names[z.rule],f'{int(z.n_train):,}',f'{z.selected_lambda:g}',num(z.base_twcrps_mm),ci(z),num(z.residual_twcrps_mm)])
table('S3','Table S4. Historical tuning, full-ensemble differences and residual five-member loss (10⁻³ mm)',['Lead (h)','Rule','Training cases','λ','Full D','95% interval','Residual'],data,'Full D uses the adjusted reference. The residual compares retrained five-member models with an 11-member fit receiving eleven inputs. Lower values favor the first forecast. Intervals refer to full D and resample weeks and sites within files.',[9,21,14,7,11,25,13])
data=[]
for z in pd.read_csv('extra/thresholds.csv').itertuples():
    label='Local 95th' if z.cut=='local95' else str(z.cut)+' mm'
    data.append([str(z.lead),label,num(z.csg_full),num(z.csg_shift),span(z.csg_lo,z.csg_hi),num(z.D_full),num(z.D_reduced),str(z.reversals)])
table('ST','Table S5. Verification at alternative six-hour precipitation thresholds for the original model',['Lead (h)','Threshold','CSG at 51','CSG change','95% interval','D at 51','D at 11','Reversals'],data,
      'Scores in 10⁻³ mm. CSG change is loss at 11 inputs minus loss at 51 (seven-day blocks, 84,111 cases). Reversals count sign changes in adjusted D across 100 draws.',
      [9,14,11,11,23,10,10,12])

rr=pd.read_csv('reporting/results/summary.csv')
ya=pd.read_csv('year7/annual.csv')
data=[]
for tag,z0 in [('Reports',rr[rr.rule=='report']),('Omit file',rr[rr.rule=='drop29'])]+[(str(y),ya[(ya.year==y)&(ya.block==4)]) for y in [2019,2020,2022]]:
 for h in [24,48]:
  zz=z0[z0.lead==h].set_index('method')
  data.append([tag,str(h)]+[band(zz.loc[label],'skill_pp').replace('\n',' ') for label in ['CSG','Analog','Scaled']])
table('SA','Table S6. Changes in same-size skill by reporting rule and year (percentage points)',['Sample','Lead (h)','CSG','Analog','Scaled'],data,
'The screens require Belgian reports or omit the file including Luxembourg. Annual results cover 126 sites. The 95% intervals use seven-day blocks for screens and four-run blocks for years.',[14,10,24,24,28])
dd=pd.read_csv('independent/common_start.csv')
data=[]
for h in [24,48]:
 z=dd[(dd['sample']=='Europe')&(dd.reference=='paired')&(dd.lead==h)].iloc[0]
 data.append([str(h)]+[band(z,k).replace('\n',' ') for k in ['original_change','random_change','quantile_change','quantile_minus_random']])
table('SB','Table S7. Changes in European analog skill from 51 to 11 inputs (percentage points)',['Lead (h)','All 100','Random 11','Quantiles','Quantiles − random'],data,
'The starting forecast uses 100 outputs and 51 inputs. Intervals use paired seven-day blocks.',[10,21,26,21,22])

