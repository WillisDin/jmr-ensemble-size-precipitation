"""Independent spot checks for the original inputs. Run from the root of the author archive."""
import os,sys
for k in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_MAX_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import numpy as np,pandas as pd,json
def check(root,results=None):
    sys.path.insert(0,str(root/'models'))
    import csg
    source=root/'package/inputs_local'
    mask=root/'qc/tables/record_mask.csv.gz'
    out=[]
    for h in [24,48]:
        selected=np.array(json.loads((source/f'results/step{h}_original_unrestricted_subsets.json').read_text()))
        for rule in ['drop29','report']:
            train=csg.historical(source,h,'drop29' if rule=='drop29' else (mask,rule))
            u=csg.limits(train[2],np.ones(4074,bool),rule)
            test=csg.read(source,h,test=True) if rule=='drop29' else csg.covered_panel(source,h,mask,rule,test=True)
            xt,yt,ut,ct,_,_,_=csg.split(train,np.ones(4074,bool),u)
            xe,ye,ue,ce,_,_,_=csg.split(test,np.ones(730,bool),u)
            gains=np.array([yt[ct==k].sum()/xt[ct==k].astype(float).mean(1).sum() if k in ct else np.nan for k in range(5)])
            def price(x):
                z=np.maximum(0.,x-ue[:,None])
                a=np.abs(z-np.maximum(ye-ue,0)[:,None]).mean()
                z.sort(axis=1);n=z.shape[1]
                i=np.arange(1,n)
                b=(np.diff(z,axis=1)*(i*(n-i))).sum(1).mean()/(n*(n-1))
                return a-(n-1)/n*b,(1/11-1/n)*b
            f,r=price(xe.astype(float))
            s,p=price(gains[ce,None]*xe)
            out.append(dict(lead=h,rule=rule,raw_full=f,L_full=s,expected=r,exact=p,expected_input_skill_pp=100*(s/f-(s+p)/(f+r))))
    data=pd.DataFrame(out)
    if results is not None:
        facts=pd.read_csv(results/'summary.csv').query("method=='Scaled' and rule!='archived'").set_index(['lead','rule'])
        for row in data.itertuples():
            z=facts.loc[row.lead,row.rule]
            for name in ['raw_full','L_full','expected','exact','expected_input_skill_pp']:
                assert abs(z[name]-getattr(row,name))<(2.e-5 if name=='expected_input_skill_pp' else 1.e-7)
    print(data.to_string(index=False))
if __name__=='__main__':check(Path(sys.argv[1]).resolve(),Path(sys.argv[2]) if len(sys.argv)>2 else None)
