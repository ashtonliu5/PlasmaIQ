"""PlasmaIQ step 14. Run from project root after script 13.
Exploratory feature ablation prompted by prior held-out errors.
Outputs are cross-validated development estimates, not an independent test.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

out = Path(sys.argv[1]) if len(sys.argv)>1 else Path("outputs")
df = pd.read_csv(out/"model_residuals.csv")
# Explicit allowlist prevents including labels, IDs, stored predictions or residuals.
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
assert len(set(full))==62
assert df.wafer_id.is_unique and len(df)==88 and df.lot.nunique()==10
assert np.isfinite(df[full+["mean_depth","lot"]]).all().all()
y = df.mean_depth.to_numpy()
splits = list(LeaveOneGroupOut().split(df,y,df.lot))
variants = {
    "order_only":order, "original":full,
    "omit_period_mean":[f for f in full if f!="cycle_period_mean"],
    "omit_width_std":[f for f in full if f!="pulse_width_std"],
    "omit_both":[f for f in full if f not in ("cycle_period_mean","pulse_width_std")],
    "no_timing":base+order, "no_timing_no_order":base
}
pred = df[["wafer_id","lot","wafer_number","mean_depth"]].copy()
metrics = []
lots = pd.DataFrame(index=sorted(df.lot.unique()))
for name, cols in variants.items():
    model = (LinearRegression() if name=="order_only" else
             make_pipeline(StandardScaler(),Ridge(alpha=10)))
    p = cross_val_predict(model,df[cols],y,cv=splits)
    if name in ("original","order_only"):
        stored = "Ridge + Order" if name=="original" else "Wafer Order"
        np.testing.assert_allclose(p,df[stored],rtol=0,atol=1e-5)
    pred[name] = p
    err = p-y
    ae = np.abs(err)
    lots[name] = pd.Series(ae).groupby(df.lot).mean()
    metrics.append(dict(model=name,features=len(cols),MAE_nm=1000*ae.mean(),
        RMSE_nm=1000*np.sqrt(np.mean(err**2)),R2=r2_score(y,p),
        max_error_nm=1000*ae.max(),macro_lot_MAE_nm=1000*lots[name].mean()))
lots.index.name = "lot"
scores = pd.DataFrame(metrics)
print(scores.round(4).to_string(index=False))
print("\nLot MAE in nm")
print((1000*lots[["order_only","original","omit_both","no_timing"]]).round(1))
idx = df["Ridge + Order_abs_error"].nlargest(2).index
print("\nOriginal two largest misses: predictions and measured depth in micrometers")
print(pred.loc[idx].round(5).to_string(index=False))
scores.to_csv(out/"timing_ablation_metrics.csv",index=False)
pred.to_csv(out/"timing_ablation_predictions_um.csv",index=False)
(1000*lots).to_csv(out/"timing_ablation_lot_mae_nm.csv")
