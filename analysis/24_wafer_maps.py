"""Run from PlasmaIQ root after Step 21. Add --all for a PNG per wafer.
Depth in um. The shape model uses training-only PCA on mean-centered maps.
Step 21 Joint_um supplies the out-of-lot absolute mean for all shape comparisons.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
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
assert X.shape==(88,58)
maps={k:np.full_like(Y,np.nan) for k in ['historical','mean_only','order_shape','PCA_Ridge']}
for tr,te in LeaveOneGroupOut().split(X,groups=g):
    assert set(g[tr]).isdisjoint(g[te])
    maps['historical'][te]=Y[tr].mean(axis=0)
    maps['mean_only'][te]=mu[te]+shape[tr].mean(axis=0)
    maps['order_shape'][te]=mu[te]+LinearRegression().fit(X[tr,-1:],shape[tr]).predict(X[te,-1:])
    pca=PCA(n_components=5,svd_solver='full').fit(shape[tr])
    model=make_pipeline(StandardScaler(),Ridge(alpha=30))
    model.fit(X[tr],pca.transform(shape[tr]))
    maps['PCA_Ridge'][te]=mu[te]+pca.inverse_transform(model.predict(X[te]))
dest=out/'step24'
dest.mkdir(exist_ok=True)
metrics=[]
w=df[['wafer_id','lot','wafer_number']].copy()
pts=pd.DataFrame(dict(wafer_id=np.repeat(ids.to_numpy(),89),lot=np.repeat(g,89),
                      x_mm=np.tile(xy[:,0],88),y_mm=np.tile(xy[:,1],88),measured_um=Y.ravel()))
for k,v in maps.items():
    assert np.isfinite(v).all()
    if k!='historical':
        np.testing.assert_allclose(v.mean(axis=1),mu.ravel(),atol=1e-8)
    e=(v-Y)*1000
    centered=e-e.mean(axis=1,keepdims=True)
    w[k+'_MAE_nm']=abs(e).mean(axis=1)
    w[k+'_shape_MAE_nm']=abs(centered).mean(axis=1)
    pts[k+'_um']=v.ravel()
    metrics.append([k,abs(e).mean(),np.sqrt(np.mean(e**2)),abs(centered).mean(),abs(e).max()])
pts['error_nm']=e.ravel()  # PCA_Ridge is last
w['max_abs_nm']=abs(e).max(axis=1)
summary=pd.DataFrame(metrics,columns='model MAE_nm RMSE_nm shape_MAE_nm max_abs_nm'.split())
lots=w.groupby('lot')[list(w.filter(regex='_MAE_nm$'))].mean()
for label,table in [('summary',summary),('wafers',w),('points',pts),('lots',lots.reset_index())]:
    table.to_csv(dest/(label+'.csv'),index=False)
print(summary.round(2).to_string(index=False))
print('Lots beating mean-only:',(lots.PCA_Ridge_MAE_nm<lots.mean_only_MAE_nm).sum(),'/ 10')
print('Lots beating order shape:',(lots.PCA_Ridge_MAE_nm<lots.order_shape_MAE_nm).sum(),'/ 10')
typ=int((w.PCA_Ridge_MAE_nm-w.PCA_Ridge_MAE_nm.median()).abs().idxmin())
worst=int(w.max_abs_nm.idxmax())
print('Near median MAE:',ids.iloc[typ],'Largest point error:',ids.iloc[worst])
def draw(i,path,key='PCA_Ridge'):
    v=maps[key][i]
    err=(v-Y[i])*1000
    j=abs(err).argmax()
    navy='#16324a'
    fig=plt.figure(figsize=(12,5.5),facecolor='white')
    def label(x,y,s,size=11,strong=False):
        fig.text(x,y,s,fontsize=size,color=navy,weight='bold' if strong else 'normal')
    label(.038,.906,'PlasmaIQ    /    Wafer '+ids.iloc[i],20,True)
    label(.038,.837,f'Held-out lot {g[i]}   •   89 measured sites   •   '+('PCA + Ridge' if key=='PCA_Ridge' else 'Wafer position')+' shape with Step 21 mean depth',12)
    for n,(values,title) in enumerate(zip([Y[i],v,err],['Measured depth','Predicted depth','Error  ·  predicted − measured'])):
        ax=fig.add_axes([.028+.328*n,.244,.284,.505])
        ax.set(xlim=(-108,108),ylim=(-108,108),aspect='equal')
        ax.axis('off')
        ax.set_title(title,fontsize=12,color=navy,weight='bold')
        ax.add_patch(plt.Circle((0,0),102,facecolor='#f3f6f9',edgecolor='#bfced7'))
        lo,hi,cmap=(-500,500,'RdBu_r') if n==2 else (38,53,'viridis')
        im=ax.scatter(*xy.T,c=values,s=225,cmap=cmap,vmin=lo,vmax=hi,edgecolors='white',linewidths=.45)
        if n==2:
            ax.scatter(*xy[j],s=324,facecolors='none',edgecolors=navy,linewidths=1.4)
        if n!=1:
            cax=fig.add_axes([.055 if n==0 else .714,.184,.56 if n==0 else .228,.024])
            bar=fig.colorbar(im,cax=cax,orientation='horizontal',extend='both',ticks=[38,41,44,47,50,53] if n==0 else [-500,-250,0,250,500])
            bar.outline.set_visible(False)
            bar.ax.tick_params(labelsize=9,length=0)
            bar.set_label('Depth (µm)   •   shared scale' if n==0 else 'Error (nm)',fontsize=10)
    label(.038,.029,f'MAE {abs(err).mean():.1f} nm    |    Ring marks largest error {err[j]:+,.0f} nm at ({xy[j,0]:.0f}, {xy[j,1]:.0f}) mm    |    Colors saturate at scale limits',10)
    fig.savefig(path,dpi=120)
    plt.close(fig)
for i in (typ,worst):
    for k in ['PCA_Ridge','order_shape']:
        draw(i,dest/(ids.iloc[i]+'_'+k+'.png'),k)
if '--all' in sys.argv:
    folder=dest/'maps'
    folder.mkdir(exist_ok=True)
    for i,wid in enumerate(ids):
        draw(i,folder/(wid+'.png'))
print('Saved',dest)
