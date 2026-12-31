"""PlasmaIQ development benchmark. Run from the project root after Step 15.
Inner mean lot MAE selects each family's configuration and the joint selector.
Only outer held-out predictions enter the report. Repeated cohort, no external test.
"""
from sklearn.linear_model import Ridge, ElasticNet, HuberRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits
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
order=['wafer_number']
sets={'full':base+order,
      'RF_pressure':[c for c in base if c.startswith(('SourceRF','PlatenRF','RF_reflection','Pressure','ForeLinePressure'))]+order,
      'compact':[c for c in base if c.endswith(('_mean','_std')) and c.startswith(('SourceRF','PlatenRF','Pressure','ForeLinePressure','Helium','PlatenDcBias'))]+order}
X={k:df[v].to_numpy() for k,v in sets.items()}
y=df.mean_depth.to_numpy()
g=df.lot.to_numpy()
assert len(df)==88 and df.wafer_id.is_unique and df.lot.nunique()==10 and len(base)==57
saved=pd.read_csv(out/'nested_predictions.csv').set_index('wafer_id').loc[df.wafer_id]
np.testing.assert_allclose(saved.mean_depth,y)
np.testing.assert_array_equal(saved.lot,g)
models={'Ridge':{str(a):Ridge(alpha=a) for a in [0.1,1,3,10,30,100]},
        'ElasticNet':{f'{a}/{l}':ElasticNet(alpha=a,l1_ratio=l,max_iter=50000,tol=1e-6)
                      for a in [.003,.01,.03] for l in [.2,.8]},
        'PLS':{str(k):PLSRegression(n_components=k,scale=False) for k in [2,4,6,8]},
        'Huber':{str(a):HuberRegressor(alpha=a,epsilon=1.5,max_iter=5000) for a in [10,100,300]}}
grid=[(name,s,p) for name,opts in models.items() for s in sets for p in opts]
def predict(key,tr,te):
    name,s,p=key
    assert not set(g[tr]) & set(g[te])
    center=y[tr].mean()
    pipe=make_pipeline(StandardScaler(),models[name][p])
    pipe.fit(X[s][tr],y[tr]-center)
    return center+pipe.predict(X[s][te]).reshape(-1)
def split(idx):
    for a,b in LeaveOneGroupOut().split(idx,groups=g[idx]):
        yield idx[a],idx[b]
pred={'Order':saved.order_um.to_numpy(),'Step15':saved.ridge_um.to_numpy()}
choices=[]; search=[]
with threadpool_limits(limits=1):
    for tr,te in split(np.arange(len(y))):
        lot=g[te[0]]
        inner=list(split(tr))
        loss={key:1000*np.mean([abs(y[j]-predict(key,i,j)).mean() for i,j in inner]) for key in grid}
        search.extend([[lot,*key,v] for key,v in loss.items()])
        pools={name:[k for k in grid if k[0]==name] for name in models}
        pools.update({s:[k for k in grid if k[1]==s] for s in sets})
        pools['Joint']=grid
        for label,pool in pools.items():
            key=min(pool,key=loss.get)
            yp=predict(key,tr,te)
            pred.setdefault(label,np.full(len(y),np.nan))[te]=yp
            choices.append([lot,label,*key,len(sets[key[1]]),loss[key],1000*abs(yp-y[te]).mean()])
        print('Completed held-out lot',lot,flush=True)
wafer=df[['wafer_id','lot','wafer_number','mean_depth']].copy()
lots=pd.DataFrame(index=sorted(set(g)))
lots.index.name='lot'
rows=[]
for name,p in pred.items():
    assert np.isfinite(p).all()
    wafer[name+'_um']=p
    e=1000*abs(p-y)
    lots[name]=pd.Series(e).groupby(g).mean()
    rows.append([name,e.mean(),np.sqrt(np.mean(e**2)),r2_score(y,p),lots[name].mean(),
                 (lots[name]<lots.Order).sum(),e.max(),(e>=200).sum()])
summary=pd.DataFrame(rows,columns='strategy MAE_nm RMSE_nm R2 macro_MAE_nm lots_beating_order max_nm errors_ge200'.split())
np.testing.assert_allclose(summary.iloc[1].MAE_nm,121.2406,atol=.001)
print(summary.round(4).to_string(index=False))
print(lots.round(2))
for key,table in {'summary':summary,'lots':lots.reset_index(),'predictions':wafer,
    'choices':pd.DataFrame(choices,columns='lot strategy family features parameter n_inputs inner_MAE_nm outer_MAE_nm'.split()),
    'search':pd.DataFrame(search,columns='lot family features parameter inner_MAE_nm'.split())}.items():
    table.to_csv(out/('benchmark_'+key+'.csv'),index=False)
