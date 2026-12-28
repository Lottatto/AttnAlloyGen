"""Compare Supplementary Fig. 23 by model and original row order."""
import sys
import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
r=pd.read_csv('results/temporal_mc.csv')
s=pd.read_excel(sys.argv[1],sheet_name="Supplementary Figure 23",skiprows=2)
np.testing.assert_array_equal(r.model,s.Model)
np.testing.assert_array_equal(r.year,s.iloc[:,5])
np.testing.assert_allclose(r.observed,s.iloc[:,6],atol=1e-7)
r['source_pred']=s.iloc[:,7]
r['source_sigma']=s.iloc[:,8]
r['pred_delta']=abs(r.predicted-r.source_pred)
r['sigma_delta']=abs(r.sigma-r.source_sigma)
r['within_range']=r.source_sigma.between(r.sigma_p025,r.sigma_p975)
r.to_csv('results/s23_comparison.csv',index=False)
rows=[]
for k,g in r.groupby('model',sort=False):
    rows.append(dict(model=k,source_R2=r2_score(g.observed,g.source_pred),R2=r2_score(g.observed,g.predicted),max_delta=g.pred_delta.max(),source_sigma=g.source_sigma.mean(),sigma=g.sigma.mean(),avg50=g.repeat_mean_sigma.mean(),sigma_MAE=g.sigma_delta.mean(),within=g.within_range.sum()))
result=pd.DataFrame(rows)
result.to_csv('results/s23_summary.csv',index=False)
print(result.to_string(index=False))
print('Within empirical range:',r.within_range.sum(),'of',len(r))
np.testing.assert_allclose(r.predicted,r.source_pred,atol=1e-5,rtol=0)
