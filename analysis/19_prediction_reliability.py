"""Exploratory sensor-only flags for Step 15 predictions. Run from PlasmaIQ root.
200 nm and the 80th percentile are illustrative engineering choices.
Thresholds pool out-of-lot calibration scores from the nine training lots.
No error labels or wafer positions enter scoring. This is not a fault classifier.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score, pairwise_distances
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
X=df[base].to_numpy()
lots=df.lot.to_numpy()
assert X.shape==(88,57) and len(rf)==22 and np.isfinite(X).all()
assert df.wafer_id.is_unique and df.lot.nunique()==10
methods=['RF_max_z','joint_distance','nearest_5']
def score(train,test):
    assert set(lots[train]).isdisjoint(lots[test])
    scaler=StandardScaler().fit(X[train])
    a,b=scaler.transform(X[train]),scaler.transform(X[test])
    return np.column_stack([abs(b[:,rf]).max(axis=1),
        np.sqrt(LedoitWolf().fit(a).mahalanobis(b)),
        np.sort(pairwise_distances(b,a),axis=1)[:,:5].mean(axis=1)])
parts=[]
for tr,te in LeaveOneGroupOut().split(X,groups=lots):
    calibration=np.vstack([score(tr[i],tr[j]) for i,j in
        LeaveOneGroupOut().split(X[tr],groups=lots[tr])])
    cuts=np.quantile(calibration,quantile,axis=0)
    new=score(tr,te)
    for j,name in enumerate(methods):
        part=df.iloc[te][['wafer_id','lot','wafer_number']].copy()
        part['method']=name
        part['score']=new[:,j]
        part['threshold']=cuts[j]
        part['flag']=new[:,j]>cuts[j]
        parts.append(part)
# Attach measured outcomes only after freezing all flags.
saved=pd.read_csv(out/'nested_predictions.csv')
assert len(saved)==88 and saved.wafer_id.is_unique
aligned=saved.set_index('wafer_id').loc[df.wafer_id]
np.testing.assert_allclose(aligned.mean_depth,df.mean_depth)
np.testing.assert_array_equal(aligned.lot,df.lot)
saved['abs_nm']=1000*abs(saved.ridge_um-saved.mean_depth)
assert np.isfinite(saved.abs_nm).all()
r=pd.concat(parts).merge(saved[['wafer_id','abs_nm']],on='wafer_id',validate='many_to_one')
r['large']=r.abs_nm>=limit_nm
r['caught']=r.flag & r.large
r['false_alarm']=r.flag & ~r.large
r['missed']=~r.flag & r.large
rows=[]
for name,d in r.groupby('method',sort=False):
    f=d.flag
    assert len(d)==88 and d.wafer_id.is_unique
    rows.append([name,f.sum(),d.caught.sum(),d.false_alarm.sum(),d.missed.sum(),
                 d.large[f].mean(),d.flag[d.large].mean(),d.abs_nm[f].mean(),
                 d.abs_nm[~f].mean(),roc_auc_score(d.large,d.score/d.threshold)])
summary=pd.DataFrame(rows,columns='method alerts caught false_alarms missed precision recall flagged_MAE_nm unflagged_MAE_nm auc'.split())
bylot=r.groupby(['method','lot'])[['flag','large','caught','false_alarm','missed']].sum()
r.to_csv(out/'reliability_wafers.csv',index=False)
summary.to_csv(out/'reliability_summary.csv',index=False)
bylot.to_csv(out/'reliability_lots.csv')
print(f'{sum(saved.abs_nm>=limit_nm)} of 88 errors >= {limit_nm} nm. Overall MAE {saved.abs_nm.mean():.2f} nm')
print(summary.round(3).to_string(index=False))
print('Lot 7 flags')
print(r[r.lot==7].pivot(index=['wafer_id','abs_nm'],columns='method',values='flag').to_string())
