"""Exploratory RF diagnostics after Step 17. Fixed fold-specific alpha for paired refits. All references exclude the test lot."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score

out = Path(sys.argv[1]) if len(sys.argv)>1 else Path("outputs")
df = pd.read_csv(out/"model_residuals.csv")
sensors = ("Pressure ForeLinePressure SourceRFLoadPower SourceRFReflectedPower "
           "PlatenRFLoadPower PlatenRFReflectedPower PlatenDcBias Heater2Temp "
           "Heater3Temp Heater4Temp HeliumBPFlow HeliumBPPressure").split()
phase = "Pressure SourceRFLoadPower SourceRFReflectedPower PlatenRFLoadPower PlatenDcBias".split()
base = [s+"_"+f for s in sensors for f in ("mean","std","drift")]
base += [s+"_"+f for s in phase for f in ("Gas4","Gas5","phase_difference")]
base += "Gas4_active_mean Gas5_active_mean Gas4_active_std Gas5_active_std RF_reflection_ratio DC_bias_abs_mean".split()
timing = "cycle_period_mean cycle_period_std pulse_width_mean pulse_width_std".split()
order = ["wafer_number"]
full = base + timing + order
assert df.wafer_id.is_unique and len(df)==88 and df.lot.nunique()==10
assert len(set(full))==62 and np.isfinite(df[full+["mean_depth","lot"]]).all().all()
y = df.mean_depth.to_numpy()
g = df.lot.to_numpy()
variants = {"no_timing":base+order,"with_timing":full}

folds = pd.read_csv(out/'nested_lots.csv').set_index('lot')
saved = pd.read_csv(out/'nested_predictions.csv').set_index('wafer_id')
if not folds.index.is_unique or not saved.index.is_unique:
    raise ValueError("Duplicate lot or wafer_id in Step 15 outputs")
saved = saved.loc[df.wafer_id]
np.testing.assert_allclose(saved.mean_depth,y)
np.testing.assert_array_equal(saved.lot,g)
prior = pd.read_csv(out/'wafer_diagnostics.csv').set_index('wafer_id').loc[df.wafer_id]
rf = [c for c in base if c.startswith(('SourceRF','PlatenRF','RF_reflection'))]
details, comparisons = [], []
for tr,te in LeaveOneGroupOut().split(df,y,g):
    lot = g[te[0]]
    fold = folds.loc[lot]
    cols = variants[fold.chosen]
    def fit(names):
        x = df[names].to_numpy()
        scaler = StandardScaler().fit(x[tr])
        model = Ridge(alpha=float(fold.alpha)).fit(scaler.transform(x[tr]),y[tr])
        z = scaler.transform(x[te])
        return model.predict(z),z,z*model.coef_*1000
    p,z,terms = fit(cols)
    np.testing.assert_allclose(p,saved.ridge_um.to_numpy()[te],rtol=0,atol=1e-7)
    np.testing.assert_allclose(terms[:,[cols.index(c) for c in rf]].sum(axis=1),
                               prior['RF power_nm'].to_numpy()[te],atol=1e-4)
    for c in rf:
        j=cols.index(c)
        train=df[c].to_numpy()[tr]
        for i,k in enumerate(te):
            v=df[c].iloc[k]
            details.append([df.wafer_id.iloc[k],lot,c,v,train.min(),train.max(),
                            v<train.min() or v>train.max(),z[i,j],terms[i,j]])
    for name,drop in [('all_RF',rf),('source_and_ratio',[c for c in rf if c.startswith(('Source','RF_'))]),
                      ('platen',[c for c in rf if c.startswith('Platen')]),
                      ('platen_load_std',['PlatenRFLoadPower_std'])]:
        q=fit([c for c in cols if c not in drop])[0]
        for k,a,b in zip(te,p,q):
            comparisons.append([df.wafer_id.iloc[k],lot,name,1000*(a-y[k]),1000*(b-y[k]),
                                1000*(abs(b-y[k])-abs(a-y[k]))])
d=pd.DataFrame(details,columns='wafer_id lot feature value train_min train_max outside_range z contribution_nm'.split())
r=pd.DataFrame(comparisons,columns='wafer_id lot removed full_error_nm refit_error_nm delta_abs_nm'.split())
s=r.pivot_table(index='lot',columns='removed',values='delta_abs_nm')
d.to_csv(out/'rf_features.csv',index=False)
r.to_csv(out/'rf_refits.csv',index=False)
s.to_csv(out/'rf_lots.csv')
print('Verified 88 predictions and RF contributions. Positive delta means removal hurt MAE (nm).')
print(s.round(2).to_string())
print('Equal-lot average',s.mean().round(2).to_string(),sep='\n')
print('Lot 7, largest contributions per wafer')
print(d[d.lot==7].sort_values('contribution_nm',key=abs,ascending=False).groupby('wafer_id').head(2).sort_values('wafer_id').round(3).to_string(index=False))
