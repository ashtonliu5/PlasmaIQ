"""Post-metrology review. Run from PlasmaIQ root after Step 25.
Exploratory thresholds, no defect labels. Only measured maps enter flagging.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
dest=Path('outputs/step26')
dest.mkdir(exist_ok=True,parents=True)
p=pd.read_csv('outputs/step25/points.csv')
p=p.sort_values(['wafer_id','x_mm','y_mm']).reset_index(drop=True)
assert p.groupby('wafer_id').lot.nunique().eq(1).all()
wide=p.pivot(index='wafer_id',columns=['x_mm','y_mm'],values='measured_um')
ids=wide.index.to_numpy()
xy=np.array(wide.columns.tolist())
y=wide.to_numpy()
assert y.shape==(88,89) and np.isfinite(y).all()
np.testing.assert_allclose(y.ravel(),p.measured_um)
np.testing.assert_allclose(p.order_pred_um*1000-p.measured_um*1000,p.order_err_nm,atol=1e-5)
lot=p.groupby('wafer_id').lot.first().loc[ids].to_numpy()
assert len(set(lot))==10
dist=np.linalg.norm(xy[:,None,:]-xy[None,:,:],axis=2)
near=(dist>0)&(dist<=27) # 19 mm pitch including diagonal neighbors
assert near.sum(axis=1).min()>=3
centered=y-np.median(y,axis=1,keepdims=True)
contrast=y-np.column_stack([np.median(y[:,mask],axis=1) for mask in near])
sites=p[['wafer_id','lot','x_mm','y_mm','measured_um','order_pred_um','order_err_nm']].copy()
sites['neighbors']=np.tile(near.sum(axis=1),len(ids))
for key,data in [('shape',centered),('local',contrast)]:
    delta=np.empty_like(data)
    spread=np.empty_like(data)
    for l in np.unique(lot):
        ref=data[lot!=l]
        loc=np.median(ref,axis=0)
        delta[lot==l]=data[lot==l]-loc
        spread[lot==l]=1.4826*np.median(abs(ref-loc),axis=0)
    assert spread.min()>0
    sites[key+'_delta_um']=delta.ravel()
    sites[key+'_z']=(delta/spread).ravel()
# Require both same-direction departures. Score is the weaker of the two.
sites['score']=np.where(sites.shape_z*sites.local_z>0,np.minimum(abs(sites.shape_z),abs(sites.local_z)),0)
sites['flag']=sites.score>=6
sites['SSE_pct']=100*sites.order_err_nm**2/(sites.order_err_nm**2).sum()
rank=sites.sort_values('score',ascending=False)
print(rank.head(8).round(3).to_string(index=False))
sensitivity=[]
for t in [4,5,6,8,10]:
    f=sites[sites.score>=t]
    sensitivity.append([t,len(f),f.wafer_id.nunique(),f.SSE_pct.sum()])
table=pd.DataFrame(sensitivity,columns=['threshold','sites','wafers','order_SSE_pct'])
print(table.round(2).to_string(index=False))
table.to_csv(dest/'thresholds.csv',index=False)
rank.to_csv(dest/'sites.csv',index=False)
rank[rank.flag].to_csv(dest/'review.csv',index=False)
sites.groupby(['wafer_id','lot']).agg(flagged=('flag','sum'),max_score=('score','max')).to_csv(dest/'wafers.csv')
navy='#15344a'
fig=plt.figure(figsize=(11,5.9),facecolor='white')
def label(x,y,s,size=11,bold=False):
    fig.text(x,y,s,fontsize=size,color=navy,weight='bold' if bold else 'normal')
label(.04,.918,'PlasmaIQ    /    Local etch-depth anomalies',20,True)
label(.04,.855,'Each dot compares a site with its neighbors, adjusted for the usual pattern at that coordinate in other lots.',11)
for n,row in enumerate(rank.drop_duplicates('wafer_id').head(2).itertuples()):
    left=.04+n*.49
    a=sites[sites.wafer_id==row.wafer_id]
    label(left,.765,f'{row.wafer_id}    /    Lot {row.lot}',14,True)
    ax=fig.add_axes([left,.245,.28,.49])
    ax.set(xlim=(-110,110),ylim=(-110,110),aspect='equal')
    ax.axis('off')
    ax.add_patch(plt.Circle((0,0),102,facecolor='#f1f5f8',edgecolor='#bbcbd4'))
    im=ax.scatter(a.x_mm,a.y_mm,c=a.local_delta_um*1000,cmap='RdBu_r',s=225,vmin=-300,vmax=300,edgecolors='white',linewidths=.6)
    f=a[a.flag]
    ax.scatter(f.x_mm,f.y_mm,s=330,facecolors='none',edgecolors=navy,linewidths=1.7)
    for i,(title,num) in enumerate([('Location',f'({row.x_mm:g}, {row.y_mm:g}) mm'),('Measured depth',f'{row.measured_um:.3f} µm'),('Local deviation',f'{row.local_delta_um:+.2f} µm'),('Review score',f'{row.score:.1f}')]):
        label(left+.284,.661-i*.114,title,10)
        label(left+.284,.62-i*.114,num,12,True)
cax=fig.add_axes([.24,.17,.52,.026])
bar=fig.colorbar(im,cax=cax,orientation='horizontal',extend='both',ticks=[-300,-150,0,150,300])
bar.set_label('Local deviation (nm)   •   Colors saturate at ±300 nm')
label(.04,.032,'Rings mark sites scoring at least 6 on both checks. All 7,832 measurements were retained.',10)
fig.savefig(dest/'PlasmaIQ_Step26.png',dpi=165)
plt.close(fig)
