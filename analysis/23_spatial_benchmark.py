"""PlasmaIQ development benchmark. Run from the project root after Step 22.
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
g=df.lot.to_numpy()
assert len(df)==88 and df.wafer_id.is_unique and df.lot.nunique()==10 and len(base)==57
saved=pd.read_csv(out/'spatial_predictions.csv')
models={'Ridge':{str(a):Ridge(alpha=a) for a in [0.1,1,3,10,30,100]},
        'ElasticNet':{f'{a}/{l}':ElasticNet(alpha=a,l1_ratio=l,max_iter=50000,tol=1e-6)
                      for a in [.003,.01,.03] for l in [.2,.8]},
        'PLS':{str(k):PLSRegression(n_components=k,scale=False) for k in [2,4,6,8]},
        'Huber':{str(a):HuberRegressor(alpha=a,epsilon=1.5,max_iter=5000) for a in [10,100,300]}}
grid=[(name,s,p) for name,opts in models.items() for s in sets for p in opts]
def predict(key,tr,te,y):
    name,s,p=key
    assert not set(g[tr]) & set(g[te])
    center=y[tr].mean()
    pipe=make_pipeline(StandardScaler(),models[name][p])
    pipe.fit(X[s][tr],y[tr]-center)
    return center+pipe.predict(X[s][te]).reshape(-1)
def split(idx):
    for a,b in LeaveOneGroupOut().split(idx,groups=g[idx]):
        yield idx[a],idx[b]
# For a pair of omitted lots A,B, the fit on the other eight is identical
# in both inner splits. Cache only the two separate validation errors.
tables={}
def keep(key,table):
    tables.setdefault(key,[]).append(table.assign(target=target))
for target in ['edge_center_difference','std_depth']:
    y=df[target].to_numpy()  # fit in micrometres
    ref=saved[saved.target==target].set_index('wafer_id').loc[df.wafer_id]
    np.testing.assert_allclose(ref.actual,1000*y)
    np.testing.assert_array_equal(ref.lot,g)
    pred={'Order':ref.order_pred.to_numpy()/1000,'Step22':ref.ridge_pred.to_numpy()/1000}
    choices=[]; search=[]; cache={}
    with threadpool_limits(limits=1):
        for tr,te in split(np.arange(len(y))):
            lot=g[te[0]]
            np.testing.assert_allclose(predict(('Ridge','full','10'),tr,te,y),pred['Step22'][te],atol=1e-8)
            inner=list(split(tr))
            for i,j in inner:
                other=g[j[0]]
                if (lot,other) in cache:
                    continue
                both=np.concatenate([te,j])
                errors=np.array([1000*abs(y[both]-predict(k,i,both,y)) for k in grid])
                cache[lot,other]=errors[:,len(te):].mean(axis=1)
                cache[other,lot]=errors[:,:len(te)].mean(axis=1)
            loss=dict(zip(grid,np.mean([cache[lot,g[j[0]]] for i,j in inner],axis=0)))
            search.extend([[lot,*k,v] for k,v in loss.items()])
            pools={name:[k for k in grid if k[0]==name] for name in models}
            pools.update({s:[k for k in grid if k[1]==s] for s in sets})
            pools['Joint']=grid
            for label,pool in pools.items():
                key=min(pool,key=loss.get)
                yp=predict(key,tr,te,y)
                pred.setdefault(label,np.full(len(y),np.nan))[te]=yp
                choices.append([lot,label,*key,len(sets[key[1]]),loss[key],1000*abs(yp-y[te]).mean()])
            print(target,'completed held-out lot',lot,flush=True)
    wafer=df[['wafer_id','lot','wafer_number']].assign(actual_nm=y*1000)
    lots=pd.DataFrame(index=sorted(set(g)))
    lots.index.name='lot'
    rows=[]
    for name,p in pred.items():
        assert np.isfinite(p).all()
        wafer[name+'_nm']=p*1000
        e=1000*abs(p-y)
        lots[name]=pd.Series(e).groupby(g).mean()
        rows.append([name,e.mean(),np.sqrt(np.mean(e**2)),r2_score(y,p),lots[name].mean(),
                     (lots[name]<lots.Order).sum(),e.max()])
    summary=pd.DataFrame(rows,columns='strategy MAE_nm RMSE_nm R2 macro_MAE_nm lots_beating_order max_nm'.split())
    print(summary.round(4).to_string(index=False))
    keep('summary',summary)
    keep('lots',lots.reset_index())
    keep('predictions',wafer)
    keep('choices',pd.DataFrame(choices,columns='lot strategy family features parameter n_inputs inner_MAE_nm outer_MAE_nm'.split()))
    keep('search',pd.DataFrame(search,columns='lot family features parameter inner_MAE_nm'.split()))
for k,parts in tables.items():
    pd.concat(parts,ignore_index=True).to_csv(out/('spatial23_'+k+'.csv'),index=False)
