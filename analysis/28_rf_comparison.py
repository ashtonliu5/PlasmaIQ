"""Paired exploratory test using Step 15's no-timing Ridge with fixed alpha=10.
Step 27 features joined by wafer ID. No model selection or metrology inputs."""
from sklearn.preprocessing import StandardScaler
order=["wafer_number"]
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
out=Path('outputs')
df = pd.read_csv(out/"model_residuals.csv")
sensors = ("Pressure ForeLinePressure SourceRFLoadPower SourceRFReflectedPower "
           "PlatenRFLoadPower PlatenRFReflectedPower PlatenDcBias Heater2Temp "
           "Heater3Temp Heater4Temp HeliumBPFlow HeliumBPPressure").split()
phase = "Pressure SourceRFLoadPower SourceRFReflectedPower PlatenRFLoadPower PlatenDcBias".split()
base = [s+"_"+f for s in sensors for f in ("mean","std","drift")]
base += [s+"_"+f for s in phase for f in ("Gas4","Gas5","phase_difference")]
base += "Gas4_active_mean Gas5_active_mean Gas4_active_std Gas5_active_std RF_reflection_ratio DC_bias_abs_mean".split()
extra=pd.read_csv(out/'step27/rf_candidates.csv')
df=df.merge(extra,on='wafer_id',validate='one_to_one',how='left')
new=list(extra.columns[1:])
assert len(df)==88 and len(new)==10 and df.lot.nunique()==10
assert np.isfinite(df[base+order+new]).all().all()
dest=out/'step28'
dest.mkdir(exist_ok=True,parents=True)
rows=[]; details=[]
for target in ['mean_depth','edge_center_difference','std_depth']:
    y=df[target].to_numpy()
    for tr,te in LeaveOneGroupOut().split(df,groups=df.lot):
        block=df.iloc[te][['wafer_id','lot']].assign(target=target,actual_nm=y[te]*1000)
        for label,cols in [('baseline',base+order),('expanded',base+order+new)]:
            X=df[cols].to_numpy()
            model=make_pipeline(StandardScaler(),Ridge(alpha=10))
            block[label+'_nm']=model.fit(X[tr],y[tr]).predict(X[te])*1000
        details.append(block)
pred=pd.concat(details,ignore_index=True)
for label in ['baseline','expanded']:
    pred[label+'_abs_nm']=abs(pred[label+'_nm']-pred.actual_nm)
lots=pred.groupby(['target','lot'])[['baseline_abs_nm','expanded_abs_nm']].mean().reset_index()
for target,d in pred.groupby('target'):
    l=lots[lots.target==target]
    rows.append([target,d.baseline_abs_nm.mean(),d.expanded_abs_nm.mean(),(l.expanded_abs_nm<l.baseline_abs_nm).sum(),r2_score(d.actual_nm,d.expanded_nm)])
summary=pd.DataFrame(rows,columns='target baseline_MAE_nm expanded_MAE_nm lots_improved expanded_R2'.split())
print(summary.round(4).to_string(index=False))
for label,table in [('summary',summary),('predictions',pred),('lots',lots)]:
    table.to_csv(dest/(label+'.csv'),index=False)
