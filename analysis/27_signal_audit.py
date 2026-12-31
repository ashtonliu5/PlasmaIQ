"""Run from PlasmaIQ root. Uses h5py, pandas and numpy.
RF threshold is an exploratory filter on decoded source load, not a recipe label.
"""
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import re
raw=Path('data/raw')
out=Path('outputs/step27')
out.mkdir(exist_ok=True,parents=True)
met=set(pd.read_csv(raw/'Si_Oxide_etch_89_points.csv').experiment_key)
with h5py.File(raw/'Dictionary_process.nc') as h:
    assert set(h)=={'x','data'}
    lookup=h['data'][:]
channels=['PlatenRFLoadCapacitor','PlatenRFTuningCapacitor','SourceRFTuningCapacitor','PlatenRFPeakToPeak','SourceRFPeakToPeak']
rows=[]; runs=[]; features=[]
with h5py.File(raw/'Process_data.nc') as h:
    for name in sorted(h):
        group=h[name]
        assert set(group)=={'feature','time','times','data'}
        wid=re.fullmatch(r'Day_(\d{4})_(\d\d)_(\d\d)_Wafer_(\d+)',name)
        key='-'.join(wid.groups()[:3])+'_'+wid[4]
        names=[n.removeprefix('Stat3_Etch_MV_') for n in group['feature'].asstr()[:]]
        codes=group['data'][:]
        t=group['times'][:]
        assert codes.shape==(len(t),len(names)) and codes.max()<len(lookup)
        frame=pd.DataFrame(lookup[codes].astype(float),columns=names)
        assert frame.columns.is_unique and np.isfinite(frame.to_numpy()).all()
        active=frame.SourceRFLoadPower>1000
        a=frame.loc[active]
        assert len(a)>1
        e=frame.EpdIntensity
        runs.append([key,key in met,len(names),len(t),len(a),np.median(np.diff(t)),e.nunique(),a.EpdIntensity.nunique(),a.EpdIntensity.min(),a.EpdIntensity.max()])
        for c in names:
            rows.append([key,c,frame[c].nunique(),a[c].nunique(),a[c].min(),a[c].max(),a[c].mean(),a[c].std(ddof=0)])
        if key in met:
            f={'wafer_id':key}
            for c in channels:
                f[c+'_mean']=a[c].mean()
                f[c+'_std']=a[c].std(ddof=0)
            features.append(f)
runs=pd.DataFrame(runs,columns='wafer_id matched channels samples active_samples median_time_step epd_unique epd_active_unique epd_active_min epd_active_max'.split())
detail=pd.DataFrame(rows,columns='wafer_id channel unique_all unique_active active_min active_max active_mean active_std'.split())
inv=detail.groupby('channel').agg(runs=('wafer_id','size'),varying=('unique_all',lambda s:(s>1).sum()),varying_active=('unique_active',lambda s:(s>1).sum()),active_min=('active_min','min'),active_max=('active_max','max')).reset_index()
feat=pd.DataFrame(features)
assert runs.wafer_id.is_unique and set(feat.wafer_id)==met
for label,table in [('runs',runs),('channel_inventory',inv),('channel_by_run',detail),('rf_candidates',feat)]:
    table.to_csv(out/(label+'.csv'),index=False)
print('Runs / matched / samples:',len(runs),len(feat),runs.samples.sum())
print('Distinct / shared channels:',len(inv),(inv.runs==len(runs)).sum())
print('Single EPD channel. No wavelength dimension in these files.')
print(inv[inv.channel.isin(channels+['EpdIntensity'])].to_string(index=False))
print('EPD values during source RF >1000')
print(runs.groupby(['epd_active_min','epd_active_max']).size().head(12))
print('Saved',out)
