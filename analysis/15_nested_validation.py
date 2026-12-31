"""PlasmaIQ: nested leave-one-lot-out evaluation for mean Si depth.
Run from project root: python scripts/15_nested_validation.py
Reuses script 13's table, never its prediction or residual columns.
Development analysis: the timing ablation hypothesis used this same cohort.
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
alphas = [0.1,1,10,100,1000]
logo = LeaveOneGroupOut()
p = np.full(len(y),np.nan)
b = p.copy()
folds, searches = [], []

def predict(cols,alpha,tr,te):
    model = make_pipeline(StandardScaler(),Ridge(alpha=alpha))
    X = df[cols].to_numpy()
    return model.fit(X[tr],y[tr]).predict(X[te])

for train,test in logo.split(df,y,g):
    lot = g[test[0]]
    assert not set(g[train]) & set(g[test])
    # Inner split indices refer to the nine outer training lots only.
    inner = [(train[i],train[j]) for i,j in logo.split(train,groups=g[train])]
    candidates = []
    for name,cols in variants.items():
        for alpha in alphas:
            errors = [np.mean(abs(predict(cols,alpha,i,j)-y[j])) for i,j in inner]
            score = 1000*np.mean(errors)  # equal weight per validation lot
            searches.append([lot,name,alpha,score])
            candidates.append((score,name,alpha))
    score,name,alpha = min(candidates)
    p[test] = predict(variants[name],alpha,train,test)
    x = df[order].to_numpy()
    b[test] = LinearRegression().fit(x[train],y[train]).predict(x[test])
    folds.append([lot,len(test),name,alpha,score,1000*np.mean(abs(p[test]-y[test])),
                  1000*np.mean(abs(b[test]-y[test]))])

assert np.isfinite(p).all() and np.isfinite(b).all()
f = pd.DataFrame(folds,columns=["lot","n","chosen","alpha","inner_MAE_nm","ridge_nm","order_nm"])
print(f.round(2).to_string(index=False))
print("Lots beating order:",(f.ridge_nm<f.order_nm).sum(),"/",len(f))
rows = []
for label,yp in [("order",b),("ridge",p)]:
    err = 1000*(yp-y)
    rows.append([label,np.mean(abs(err)),np.sqrt(np.mean(err**2)),r2_score(y,yp),
                 f[label+"_nm"].mean(),np.max(abs(err))])
m = pd.DataFrame(rows,columns=["model","MAE_nm","RMSE_nm","R2","macro_lot_MAE_nm","max_abs_nm"])
print(m.round(4).to_string(index=False))
m.to_csv(out/"nested_metrics.csv",index=False)
f.to_csv(out/"nested_lots.csv",index=False)
pd.DataFrame(searches,columns=["outer_lot","variant","alpha","inner_MAE_nm"]).to_csv(
    out/"nested_search.csv",index=False)
df[["wafer_id","lot","wafer_number","mean_depth"]].assign(
    ridge_um=p,order_um=b).to_csv(out/"nested_predictions.csv",index=False)
