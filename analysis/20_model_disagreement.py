"""Exploratory disagreement alerts for Step 15 predictions. Run from project root.
Fixed monitoring models, not re-tuned predictors. All training and cutoff
calibration exclude the entire outer test lot. Spread is not an error bar.
"""
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import Ridge,LinearRegression
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import make_pipeline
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
limit_nm,quantile=200,0.80
rf=[i for i,c in enumerate(base) if c.startswith(('SourceRF','PlatenRF','RF_reflection'))]
features=base+['wafer_number']
x=df[features].to_numpy()
y=df.mean_depth.to_numpy()
g=df.lot.to_numpy()
assert df.wafer_id.is_unique and len(df)==88 and len(set(g))==10 and len(rf)==22
names=['ensemble_spread','RF_gap','order_gap']
def monitor(tr,te):
    assert set(g[tr]).isdisjoint(g[te])
    def predict(model,X):
        return model.fit(X[tr],y[tr]).predict(X[te])*1000
    def ridge(X):
        return predict(make_pipeline(StandardScaler(),Ridge(alpha=10)),X)
    full=ridge(x)
    no_rf=ridge(np.delete(x,rf,axis=1))
    order=predict(LinearRegression(),x[:,[-1]])
    trees=predict(ExtraTreesRegressor(n_estimators=100,min_samples_leaf=3,random_state=42),x)
    return np.column_stack([np.std([full,no_rf,order,trees],axis=0),
                            abs(full-no_rf),abs(full-order)])
def split(idx):
    for a,b in LeaveOneGroupOut().split(idx,groups=g[idx]):
        yield idx[a],idx[b]
parts=[]
for tr,te in split(np.arange(len(df))):
    cal=np.vstack([monitor(i,j) for i,j in split(tr)])
    cuts=np.quantile(cal,quantile,axis=0)
    scores=monitor(tr,te)
    for j,name in enumerate(names):
        part=df.iloc[te][['wafer_id','lot']].copy()
        part['method']=name
        part['score']=scores[:,j]
        part['threshold']=cuts[j]
        part['flag']=scores[:,j]>cuts[j]
        parts.append(part)
# Compare against Step 19 only after locking the new alerts.
old=pd.read_csv(out/'reliability_wafers.csv')
keys=['wafer_id','lot','method','score','threshold','flag']
r=pd.concat([old[keys],*parts],ignore_index=True)
saved=pd.read_csv(out/'nested_predictions.csv').set_index('wafer_id').loc[df.wafer_id]
np.testing.assert_allclose(saved.mean_depth,y)
np.testing.assert_array_equal(saved.lot,g)
err=1000*abs(saved.ridge_um-saved.mean_depth)
np.testing.assert_allclose(old.abs_nm,old.wafer_id.map(err),atol=1e-5)
r['abs_nm']=r.wafer_id.map(err)
r['large']=r.abs_nm>=limit_nm
r['relative_score']=r.score/r.threshold
assert r.threshold.gt(0).all() and r.flag.dtype==bool
flags=r.pivot(index='wafer_id',columns='method',values='flag')
assert flags.shape==(88,6) and not flags.isna().any().any()
prior=flags[old.method.unique()].any(axis=1)
r['caught']=r.flag & r.large
r['new_catch']=r.caught & ~r.wafer_id.map(prior)
r['false_alarm']=r.flag & ~r.large
r['missed']=~r.flag & r.large
summary=[]
for name,d in r.groupby('method',sort=False):
    f=d.flag
    # Retrospective equal-budget ranking, not a live cutoff.
    top=d.nlargest(15,'relative_score')
    summary.append([name,f.sum(),d.caught.sum(),d.false_alarm.sum(),d.missed.sum(),
        d.new_catch.sum(),d.large[f].mean(),d.flag[d.large].mean(),top.large.sum(),
        roc_auc_score(d.large,d.relative_score)])
summary=pd.DataFrame(summary,columns='method alerts caught false_alarms missed new_vs_any19 precision recall caught_top15 auc'.split())
summary.to_csv(out/'disagreement_summary.csv',index=False)
r.to_csv(out/'disagreement_wafers.csv',index=False)
r.groupby(['method','lot'])[['flag','large','caught','false_alarm','missed','new_catch']].sum().to_csv(out/'disagreement_lots.csv')
print(summary.round(3).to_string(index=False))
print('Step 19 union versus any of the three new monitors:')
for name,f in [('Step 19',prior),('Step 20',flags[names].any(axis=1)),('Both steps combined',flags.any(axis=1))]:
    print(name, 'alerts',f.sum(),'caught',(f & (err>=limit_nm)).sum())
print(flags.loc[saved[saved.lot==7].index].assign(error_nm=err.round(1)).to_string())
