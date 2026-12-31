"""A size curve nested around the original unrestricted draws. Insertion order rerandomized."""
from pathlib import Path
import numpy as np,pandas as pd,sys,json
base=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(base/'package'))
from m2_replay import load_cases,evaluate
root=base/'package/inputs_local'
rows=[]
def raw(a):
    z=np.maximum(a,u[:,None]);n=z.shape[1]
    pair=np.sort(z,axis=1)@(2*np.arange(n)-n+1)
    ae=np.abs(z-np.maximum(u,y)[:,None]).mean(1)
    return np.array([ae-pair/(n*(n-1)),ae-pair/n**2])
result=[];draws_out=[]
for h in (24,48):
    x,y,u,doy,cc,day=load_cases(root,h,with_index=True)
    par=np.asarray(json.loads((root/f'inputs/outputs/models/step{h}_m2_summary.json').read_text())['final_fit']['params'])
    b=par[cc]+par[5]*np.sin(2*np.pi*doy/365.25)+par[6]*np.cos(2*np.pi*doy/365.25)
    subsets=json.loads((root/f'results/step{h}_original_unrestricted_subsets.json').read_text())
    rng=np.random.default_rng(7291+h)
    orders=[np.r_[rng.permutation(draw),rng.permutation(np.setdiff1d(np.arange(51),draw))] for draw in subsets]
    def get(ix):
        a=x[:,ix];v=evaluate(a,y,u,np.maximum(u,1),b,par,True);r=raw(a)
        return np.array([v,r[0],r[1],v-r[0],v-r[1]])
    full=get(np.arange(51))
    for m in [5,11,21,31,41,51]:
        total=np.zeros_like(full);vals=[]
        for i,order in enumerate(orders):
            a=get(order[:m]);total+=a/100;vals.append(a.mean(1))
            draws_out.append(dict(lead=h,n=m,draw=i,**dict(zip(['csg','adj','emp','d_adj','d_emp'],vals[-1]))))
        v=np.array(vals)
        if m==51:total=full
        for key,vals1 in zip(['d_adj','d_emp'],total[3:]):
            rows.extend(zip([h]*730,[m]*730,[key]*730,np.arange(730),np.bincount(day),np.bincount(day,weights=vals1)))
        for j,key in enumerate(['csg','adj','emp','d_adj','d_emp']):
            full_mean=full[j].mean()
            result.append(dict(lead=h,n=m,metric=key,full=full_mean,mean=total[j].mean(),change=total[j].mean()-full_mean,mcse=v[:,j].std(ddof=1)/10,flips=(v[:,j]*full_mean<0).sum() if j>=3 else ''))
        print(h,m,result[-2],flush=True)
pd.DataFrame(rows,columns=['lead','n','metric','day','cases','total']).to_csv(base/'points'/'daily.csv',index=False,mode='x',float_format='%.15g')
