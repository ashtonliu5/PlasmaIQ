"""Run from PlasmaIQ root after Step 16. All depth inputs are in um."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
out=Path('outputs')
d=pd.read_csv(out/'nested_predictions.csv')
w=pd.read_csv(out/'wafer_contributions.csv')
d=d.merge(w[['wafer_id','RF power_nm','prediction_nm']],on='wafer_id',validate='one_to_one',how='left')
np.testing.assert_allclose(d.ridge_um*1000,d.prediction_nm)
# A nonlinear benchmark using the mean at each position from other lots only.
for lot in d.lot.unique():
    test=d.lot.eq(lot)
    means=d.loc[~test].groupby('wafer_number').mean_depth.mean()
    d.loc[test,'position_um']=d.loc[test,'wafer_number'].map(means)
assert d.position_um.notna().all()
for col in ['order','position','ridge']:
    err=(d[col+'_um']-d.mean_depth)*1000
    d[col+'_error_nm']=err
    print(col,'MAE (nm)',round(err.abs().mean(),2))
scores=d.filter(regex='_error_nm$').abs().groupby(d.lot).mean()
print(scores.round(2))
print(d[d.lot==7][['wafer_id','ridge_error_nm','RF power_nm']].round(1))
d.to_csv(out/'wafer_diagnostics.csv',index=False)
navy,teal,orange='#15334C','#007B76','#C04B21'
plt.rcParams.update({'font.size':10,'text.color':navy,'axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy})
fig,(a,b)=plt.subplots(1,2,figsize=(11,4.9))
fig.subplots_adjust(left=.074,right=.976,top=.74,bottom=.19,wspace=.29)
fig.text(.035,.91,'PlasmaIQ   /   Silicon etch depth',fontsize=19,weight='bold')
fig.text(.035,.843,'88 wafers across 10 lots    •    Each prediction uses training data from the other nine lots',fontsize=11)
for ax in (a,b):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#E0E8EC')
    ax.tick_params(length=0,pad=6)
a.set_title('Depth falls with wafer position',loc='left',weight='bold',pad=10)
for _,g in d.groupby('lot'):
    g=g.sort_values('wafer_number')
    a.plot(g.wafer_number,g.mean_depth,color='#B3C5D2',lw=1,marker='.',ms=4)
m=d.groupby('wafer_number').mean_depth.mean()
a.plot(m.index,m,color=navy,marker='o',lw=2.5,ms=5)
a.set(xticks=range(1,11),xlabel='Wafer position in lot',ylabel='Measured mean depth (µm)')
b.set_title('Predicted vs. measured depth',loc='left',weight='bold',pad=10)
b.plot([42.8,44.6],[42.8,44.6],ls='--',color=navy,lw=1)
for flag in [False,True]:
    g=d[d.lot.eq(7)==flag]
    b.scatter(g.mean_depth,g.ridge_um,s=32,color=orange if flag else teal,alpha=.85,edgecolors='white',linewidths=.5)
b.set(xlabel='Measured depth (µm)',ylabel='Predicted depth (µm)',xlim=(42.8,44.6),ylim=(42.8,44.6),xticks=[43,43.5,44,44.5])
fig.text(.074,.035,'Gray lines show lots. The dark line shows their average.',fontsize=9)
fig.text(.58,.035,'Orange marks Lot 7. The dashed line shows perfect agreement.',fontsize=9)
fig.savefig(out/'PlasmaIQ_wafer_diagnostics.png',dpi=180)
