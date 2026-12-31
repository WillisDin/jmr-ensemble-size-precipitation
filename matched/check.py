"""Verify matched-refit diagnostics using the supplied score tables only."""
from pathlib import Path
import numpy as np
import pandas as pd

def verify():
    data=Path(__file__).resolve().parent/'results'
    f=pd.read_csv(data/'fits.csv')
    s=pd.read_csv(data/'summary.csv')
    q=pd.read_csv(data/'quarter.csv')
    assert len(f)==64 and f.converged.all() and f.gradient_inf.max()<1e-5
    assert len(s)==72 and len(q)==16 and (s.lo_mm<s.hi_mm).all()
    for h in (24,48):
        fq=f[f.lead==h]
        tabs=q[q.lead==h]
        assert len(fq)==32 and len(tabs)==8 and tabs.n.sum()==84111
        assert (fq.groupby('quarter').size()==4).all()
        assert (fq[fq.seed==0].train_size==51).all() and (fq[fq.seed!=0].train_size==11).all()
        assert (fq.groupby('quarter').n_train.nunique()==1).all()
        assert sorted((730-fq.n_days_test-fq.n_days_train).tolist())==[7]*8+[14]*24
        src=s[s.lead==h].pivot(index='metric',columns='seed',values='mean_mm')
        mean=src[0]
        np.testing.assert_allclose(mean,src.drop(columns=0).mean(axis=1),rtol=0.,atol=1e-12)
        np.testing.assert_allclose(mean,np.average(tabs[mean.index].values,axis=0,weights=tabs.n),rtol=0.,atol=1e-12)
        for frame in (src,tabs):
            for a,b,c in [('matched','L11_11','L51_51'),('fixed51','L51_11','L51_51'),
                          ('fixed11','L11_11','L11_51'),('refit11','L11_11','L51_11'),
                          ('refit51','L51_51','L11_51')]:
                v=frame.T if frame is src else frame
                np.testing.assert_allclose(v[a],v[b]-v[c],rtol=0.,atol=1e-12)
    print('Verified size-matched cross-fitting sample sizes, fit status, quarterly contrasts and seed means.')
if __name__=='__main__':
    verify()
