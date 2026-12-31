"""Run from PlasmaIQ root after Step 24. Nested shape tuning uses equal-lot
centered MAE only. Step 21 out-of-fold means enter only the final evaluation.
One-site sensitivity changes scoring only. All observations retained for fitting.
"""
from sklearn.linear_model import MultiTaskElasticNet
from threadpoolctl import threadpool_limits
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge,LinearRegression
from sklearn.pipeline import make_pipeline
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
out=Path('outputs')
df = pd.read_csv(out/"model_residuals.csv")
sensors = ("Pressure ForeLinePressure SourceRFLoadPower SourceRFReflectedPower "
           "PlatenRFLoadPower PlatenRFReflectedPower PlatenDcBias Heater2Temp "
           "Heater3Temp Heater4Temp HeliumBPFlow HeliumBPPressure").split()
phase = "Pressure SourceRFLoadPower SourceRFReflectedPower PlatenRFLoadPower PlatenDcBias".split()
base = [s+"_"+f for s in sensors for f in ("mean","std","drift")]
base += [s+"_"+f for s in phase for f in ("Gas4","Gas5","phase_difference")]
base += "Gas4_active_mean Gas5_active_mean Gas4_active_std Gas5_active_std RF_reflection_ratio DC_bias_abs_mean".split()
order=['wafer_number']
raw=pd.read_csv('data/raw/Si_Oxide_etch_89_points.csv')
ids=df.wafer_id
b=pd.read_csv(out/'benchmark_predictions.csv').set_index('wafer_id').loc[ids]
wide=raw.pivot(index='experiment_key',columns=['X','Y'],values='si_etch')
assert ids.is_unique and set(ids)==set(wide.index) and wide.shape==(88,89)
Y=wide.loc[ids].to_numpy()
xy=np.array(wide.columns.tolist())/1000
g=df.lot.to_numpy()
for key,col in [('lot_number','lot'),('wafer_number','wafer_number')]:
    np.testing.assert_array_equal(raw[key],raw.experiment_key.map(df.set_index('wafer_id')[col]))
    np.testing.assert_array_equal(b[col],df[col])
assert np.isfinite(Y).all() and len(set(g))==10
m=Y.mean(axis=1,keepdims=True)
np.testing.assert_allclose(m.ravel(),b.mean_depth,atol=1e-7)
np.testing.assert_allclose(m.ravel(),df.mean_depth,atol=1e-7)
shape=Y-m
mu=b.Joint_um.to_numpy()[:,None]
X=df[base+order].to_numpy()
dest=out/'step25'
dest.mkdir(exist_ok=True)
def folds(idx):
    for a,c in LeaveOneGroupOut().split(idx,groups=g[idx]):
        yield idx[a],idx[c]
def candidates(tr,te):
    assert set(g[tr]).isdisjoint(g[te])
    seq=LinearRegression().fit(X[tr,-1:],shape[tr])
    baseline=seq.predict(X[te,-1:])
    yield 'order',baseline
    scaler=StandardScaler().fit(X[tr])
    for mode in ['direct','correction']:
        direct=mode=='direct'
        z=shape[tr] if direct else shape[tr]-seq.predict(X[tr,-1:])
        offset=0 if direct else baseline
        pca=PCA(n_components=10,svd_solver='full').fit(z)
        scores=pca.transform(z)
        for family,alphas in [('ridge',[3,30,100,300]),('elastic',[.01,.05,.15,.3])]:
            for alpha in alphas:
                model=Ridge(alpha=alpha) if family=='ridge' else MultiTaskElasticNet(alpha=alpha,l1_ratio=.8,max_iter=30000)
                pred=model.fit(scaler.transform(X[tr]),scores).predict(scaler.transform(X[te]))
                # All ten scores fitted jointly. Truncate reconstruction only.
                for k in [1,2,3,5,10]:
                    predshape=offset+pca.mean_+pred[:,:k]@pca.components_[:k]
                    yield f'{mode}_{family}_a{alpha}_k{k}',predshape
maps={}; search=[]; selected=[]
with threadpool_limits(limits=1):
    for tr,te in folds(np.arange(len(g))):
        loss={}
        for i,j in folds(tr):
            for name,v in candidates(i,j):
                loss.setdefault(name,[]).append(1000*abs(v-shape[j]).mean())
        score={name:np.mean(vals) for name,vals in loss.items()}
        lot=g[te[0]]
        search.extend([[lot,k,val] for k,val in score.items()])
        fits=dict(candidates(tr,te))
        picks={'order':'order','step24':'direct_ridge_a30_k5'}
        for pool in ['direct','correction','joint']:
            picks[pool]=min((k for k in score if pool=='joint' or k.startswith(pool)),key=score.get)
        for label,key in picks.items():
            maps.setdefault(label,np.full_like(Y,np.nan))[te]=mu[te]+fits[key]
            selected.append([lot,label,key,score[key]])
        print('Lot',lot,'joint selection',picks['joint'],flush=True)
pts=pd.read_csv(out/'step24'/'points.csv').set_index(['wafer_id','x_mm','y_mm'])
index=pd.MultiIndex.from_arrays([np.repeat(ids.to_numpy(),89),np.tile(xy[:,0],88),np.tile(xy[:,1],88)],names=pts.index.names)
pts=pts.loc[index].reset_index()
np.testing.assert_allclose(pts.measured_um,Y.ravel())
for k,col in [('order','order_shape_um'),('step24','PCA_Ridge_um')]:
    np.testing.assert_allclose(pts[col],maps[k].ravel(),rtol=0,atol=1e-7)
mask=((pts.wafer_id=='2024-08-01_07')&(pts.x_mm==-76)&(pts.y_mm==-38)).to_numpy()
assert mask.sum()==1
lots=pd.DataFrame(index=sorted(set(g)))
lots.index.name='lot'
w=df[['wafer_id','lot','wafer_number']].copy()
rows=[]
for name,v in maps.items():
    assert np.isfinite(v).all()
    np.testing.assert_allclose(v.mean(axis=1),mu.ravel(),atol=1e-8)
    e=(v-Y)*1000
    centered=e-e.mean(axis=1,keepdims=True)
    other=e.ravel()[~mask]
    w[name+'_MAE_nm']=abs(e).mean(axis=1)
    lots[name]=pd.Series(abs(e).mean(axis=1)).groupby(g).mean()
    pts[name+'_pred_um']=v.ravel()
    pts[name+'_err_nm']=e.ravel()
    rows.append([name,abs(e).mean(),np.sqrt(np.mean(e**2)),abs(centered).mean(),(lots[name]<lots.order-1e-7).sum(),
        abs(other).mean(),np.sqrt(np.mean(other**2)),100*e.ravel()[mask][0]**2/(e**2).sum()])
summary=pd.DataFrame(rows,columns='model MAE_nm RMSE_nm shape_MAE_nm wins_vs_order MAE_except_site RMSE_except_site site_SSE_pct'.split())
print(summary.round(3).to_string(index=False))
print(lots.round(2))
for key,table in {'summary':summary,'lots':lots.reset_index(),'wafers':w,'points':pts.rename(columns={'error_nm':'step24_original_error_nm'}),
    'choices':pd.DataFrame(selected,columns=['lot','strategy','choice','inner_shape_MAE_nm']),
    'search':pd.DataFrame(search,columns=['lot','candidate','inner_shape_MAE_nm'])}.items():
    table.to_csv(dest/(key+'.csv'),index=False)
# Post-hoc review, no impact on model fitting or ranking.
review=pts.loc[pts.order_err_nm.abs().nlargest(10).index,
    ['wafer_id','lot','x_mm','y_mm','measured_um','order_pred_um','order_err_nm']].copy()
review['squared_error_pct']=100*review.order_err_nm**2/(pts.order_err_nm**2).sum()
for i,r in review.iterrows():
    peers=pts[(pts.x_mm==r.x_mm)&(pts.y_mm==r.y_mm)&(pts.wafer_id!=r.wafer_id)]
    review.loc[i,'other_min_um']=peers.measured_um.min()
    review.loc[i,'other_median_um']=peers.measured_um.median()
    review.loc[i,'other_max_um']=peers.measured_um.max()
review.to_csv(dest/'site_review.csv',index=False)
print('Largest two baseline errors, share of squared error (%)',round(review.squared_error_pct.iloc[:2].sum(),2))
