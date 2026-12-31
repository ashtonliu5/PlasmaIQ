"""Run from PlasmaIQ root after 15. Exploratory drop-group sensitivity.
Each reduced fit retains the corresponding full model's chosen alpha.
Positive delta = removing this group increased held-out MAE.
Contributions are relative to the training mean and are not causal effects.
"""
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
groups = {
    'Wafer order': ('wafer_number',),
    'Pressure': ('Pressure','ForeLinePressure'),
    'RF power': ('SourceRF','PlatenRF','RF_reflection'),
    'DC bias': ('PlatenDcBias','DC_bias'),
    'Heater temperature': ('Heater',),
    'Backside helium': ('Helium',),
    'Gas flow': ('Gas4_active','Gas5_active'),
    'Pulse timing': ('cycle_period','pulse_width')
}
rows, explanations = [], []
for tr,te in LeaveOneGroupOut().split(df,y,g):
    lot = g[te[0]]
    fold = folds.loc[lot]
    cols = variants[fold.chosen]
    def fit(features):
        X = df[features].to_numpy()
        model = make_pipeline(StandardScaler(),Ridge(alpha=float(fold.alpha)))
        model.fit(X[tr],y[tr])
        return model.predict(X[te]), model[0].transform(X[te])*model[1].coef_*1000
    pred,terms = fit(cols)
    np.testing.assert_allclose(pred,saved.ridge_um.to_numpy()[te],rtol=0,atol=1e-7)
    baseline = abs(pred-y[te]).mean()*1000
    detail = df.iloc[te][['wafer_id','lot','wafer_number']].copy()
    detail['actual_nm'] = y[te]*1000
    detail['prediction_nm'] = pred*1000
    detail['error_nm'] = (pred-y[te])*1000
    detail['training_mean_nm'] = y[tr].mean()*1000
    used = []
    for group,prefix in groups.items():
        idx = [i for i,c in enumerate(cols) if c.startswith(prefix)]
        if not idx:
            continue
        used.extend(idx)
        contribution = terms[:,idx].sum(axis=1)
        detail[group+'_nm'] = contribution
        reduced,_ = fit([c for c in cols if not c.startswith(prefix)])
        mae = abs(reduced-y[te]).mean()*1000
        rows.append([lot,group,len(te),baseline,mae,mae-baseline,abs(contribution).mean()])
    assert sorted(used)==list(range(len(cols)))
    np.testing.assert_allclose(terms.sum(axis=1)+y[tr].mean()*1000,pred*1000,atol=1e-6)
    explanations.append(detail)
scores = pd.DataFrame(rows,columns=['lot','group','n','full_nm','without_nm','delta_nm','mean_abs_contribution_nm'])
summary = scores.groupby('group').agg(macro_delta_nm=('delta_nm','mean'),
    median_delta_nm=('delta_nm','median'),lots_helped=('delta_nm',lambda x:(x>0).sum()),
    lots_tested=('lot','size'),macro_abs_contribution_nm=('mean_abs_contribution_nm','mean')).sort_values('macro_delta_nm',ascending=False)
wafers = pd.concat(explanations).sort_values('error_nm',key=lambda x:x.abs(),ascending=False)
summary.to_csv(out/'group_sensitivity.csv')
scores.to_csv(out/'group_by_lot.csv',index=False)
wafers.to_csv(out/'wafer_contributions.csv',index=False)
print('Verified all 88 predictions. Positive delta means removal increased MAE.')
print(summary.round(2).to_string())
print('Largest errors (predicted minus actual)')
print(wafers.iloc[:5,:6].round(2).to_string(index=False))
