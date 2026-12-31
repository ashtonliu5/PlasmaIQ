"""Spatial screening. Fixed Ridge alpha 10, no metrology inputs. All wafers retained."""
from sklearn.linear_model import Ridge, ElasticNet, HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
out = Path(sys.argv[1]) if len(sys.argv)>1 else Path("outputs")
df = pd.read_csv(out/"model_residuals.csv")
sensors = ("Pressure ForeLinePressure SourceRFLoadPower SourceRFReflectedPower "
           "PlatenRFLoadPower PlatenRFReflectedPower PlatenDcBias Heater2Temp "
           "Heater3Temp Heater4Temp HeliumBPFlow HeliumBPPressure").split()
phase = "Pressure SourceRFLoadPower SourceRFReflectedPower PlatenRFLoadPower PlatenDcBias".split()
base = [s+"_"+f for s in sensors for f in ("mean","std","drift")]
base += [s+"_"+f for s in phase for f in ("Gas4","Gas5","phase_difference")]
base += "Gas4_active_mean Gas5_active_mean Gas4_active_std Gas5_active_std RF_reflection_ratio DC_bias_abs_mean".split()
from sklearn.linear_model import LinearRegression
units={'std_depth':'nm','edge_center_difference':'nm','vertical_asymmetry':'nm','nonuniformity':'pp'}
assert df.wafer_id.is_unique and len(df)==88 and df.lot.nunique()==10
X=df[base+['wafer_number']].to_numpy()
assert X.shape==(88,58) and np.isfinite(X).all()
g=df.lot.to_numpy()
order=X[:,[-1]]
rows=[]; predictions=[]; stats=[]; lots=[]
for target,unit in units.items():
    y=df[target].to_numpy()*(1000 if unit=='nm' else 1)
    assert np.isfinite(y).all()
    stats.append([target,'%' if unit=='pp' else unit,y.min(),np.median(y),y.mean(),y.max(),df.wafer_id.iloc[y.argmax()]])
    p=np.full((len(y),3),np.nan)
    wins=0
    for tr,te in LeaveOneGroupOut().split(X,groups=g):
        assert set(g[tr]).isdisjoint(g[te])
        p[te,0]=np.median(y[tr])
        p[te,1]=LinearRegression().fit(order[tr],y[tr]).predict(order[te])
        p[te,2]=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(X[tr],y[tr]).predict(X[te])
        e=abs(p[te]-y[te,None]).mean(axis=0)
        wins+=int(e[2]<e[1])
        lots.append([target,unit,g[te[0]],*e])
    assert np.isfinite(p).all()
    mae=abs(p-y[:,None]).mean(axis=0)
    rows.append([target,unit,*mae,100*(1-mae[2]/mae[1]),wins,r2_score(y,p[:,2])])
    predictions.append(df[['wafer_id','lot','wafer_number']].assign(target=target,unit=unit,
        actual=y,median_pred=p[:,0],order_pred=p[:,1],ridge_pred=p[:,2]))
summary=pd.DataFrame(rows,columns='target error_unit median_MAE order_MAE ridge_MAE gain_vs_order_pct lots_beating_order ridge_R2'.split())
desc=pd.DataFrame(stats,columns='target unit minimum median mean maximum max_wafer'.split())
print(desc.round(4).to_string(index=False))
print(summary.round(4).to_string(index=False))
print('pp = percentage points. All 88 wafers included.')
for label,table in {'summary':summary,'distribution':desc,'predictions':pd.concat(predictions),
    'lots':pd.DataFrame(lots,columns='target error_unit lot median_MAE order_MAE ridge_MAE'.split()),
    'correlation':df[['mean_depth',*units]].corr().rename_axis('target').reset_index()}.items():
    table.to_csv(out/('spatial_'+label+'.csv'),index=False)
