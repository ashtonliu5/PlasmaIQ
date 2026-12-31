from pathlib import Path
import numpy as np
import pandas as pd
import h5py
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title='PlasmaIQ | Silicon etch',layout='wide')
D=Path(__file__).parent/'data'
teal,navy,orange='#007E77','#16354E','#CF5528'
st.markdown("""<style>
.block-container{padding-top:3.7rem;padding-bottom:2rem;max-width:1600px}
[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{border-right:1px solid #dde6ed}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]{padding-top:2rem}
[data-testid="stMetric"],[data-testid="stPlotlyChart"]{background:white;border-radius:14px;border:1px solid #dfe7ec;overflow:hidden}
/* Keep fixed white cards readable when the browser prefers dark mode. */
[data-testid="stMetric"]{padding:14px 18px;color-scheme:light}
[data-testid="stMetric"],[data-testid="stMetric"] *{
 color:#112D42 !important;
 -webkit-text-fill-color:#112D42 !important;
}
[data-testid="stPlotlyChart"]{color-scheme:light}
[data-testid="stMetricValue"]{font-weight:640;font-size:1.65rem}
h1{letter-spacing:-1.2px;font-size:2rem;padding-top:.1rem}
h3{font-size:1.15rem}
.over{color:#00796e;font-weight:750;font-size:11px;letter-spacing:1.8px;margin-bottom:4px}
.brand{font-size:30px;font-weight:800;letter-spacing:-1.4px;color:inherit}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:5px 0}
</style>""",unsafe_allow_html=True)
@st.cache_data
def load():
    return tuple(pd.read_csv(D/(name+'.csv')) for name in ('predictions','summary','lots','choices','sites','runs'))
@st.cache_data(max_entries=6)
def trace(wid):
    key='Day_'+wid[:10].replace('-','_')+'_Wafer_'+wid[-2:]
    with h5py.File(D/'raw'/'Dictionary_process.nc') as dic,h5py.File(D/'raw'/'Process_data.nc') as raw:
        r=raw[key]
        t=r['times'][:]
        data=pd.DataFrame(dic['data'][:][r['data'][:]],columns=[s.removeprefix('Stat3_Etch_MV_') for s in r['feature'].asstr()[:]])
        data.insert(0,'elapsed',t-t[0])
        return data
pred,stats,lots,choices,sites,runs=load()
targets={'mean_depth':'Mean depth','edge_center_difference':'Edge to center','std_depth':'Depth standard deviation'}
methods={'expanded':'Expanded','original':'Original','optional':'Optional RF','full58':'Fixed 58 inputs','full68':'Fixed 68 inputs'}
pages=['Overview','Equipment traces','Virtual metrology','Wafer maps','Anomaly review','Model comparison','Lot analysis']
with st.sidebar:
    st.markdown('<div class="brand">Plasma<span style="color:#00877c">IQ</span></div><div class="over">SILICON ETCH LAB</div>',unsafe_allow_html=True)
    st.divider()
    page=st.radio('Workspace',pages,label_visibility='collapsed')
    st.divider()
    target='mean_depth'
    strategy='expanded'
    if page in pages[5:]+[pages[2]]:
        target={v:k for k,v in targets.items()}[st.selectbox('Measurement',list(targets.values()))]
        strategy={v:k for k,v in methods.items()}[st.selectbox('Model search',list(methods.values()))]
    st.caption('DEVELOPMENT DATASET')
    st.write('88 wafers  ·  10 lots')
    st.caption('Historical predictions from held-out lots. No live equipment connection.')
    st.markdown('**Data**  ·  [Sayyed et al. (2025)](https://doi.org/10.5281/zenodo.17122442)  ·  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)')
    st.caption('Adapted measurements, decoded traces and derived predictions.')
def metrics(*pairs):
    for col,(k,v) in zip(st.columns(len(pairs)),pairs):
        col.metric(k,v)
def plot(fig,title,height=370,margin=None):
    fig.update_layout(template='plotly_white',paper_bgcolor='white',plot_bgcolor='white',title=dict(text=title,font_size=16,x=.045),
        margin=margin or dict(t=62,b=50,l=65,r=24),height=height,font=dict(color=navy),
        legend=dict(orientation='h',y=-.22),hoverlabel=dict(bgcolor='white',font_color=navy))
    fig.update_xaxes(gridcolor='#eaf0f4',zeroline=False)
    fig.update_yaxes(gridcolor='#eaf0f4',zeroline=False)
    st.plotly_chart(fig,theme=None,use_container_width=True,config={'displaylogo':False,'responsive':True})
def export(df,name):
    st.download_button('Export CSV',df.to_csv(index=False).encode(),name+'.csv','text/csv')
def mapview(d,col,title,mode='depth',rings=False):
    low,hi,scale={'depth':(38,53,'Viridis'),'error':(-500,500,'RdBu_r'),'local':(-300,300,'RdBu_r')}[mode]
    unit='µm' if mode=='depth' else 'nm'
    fig=go.Figure(go.Scatter(x=d.x_mm,y=d.y_mm,mode='markers',marker=dict(size=17,color=d[col],
        cmin=low,cmax=hi,colorscale=scale,showscale=True,colorbar=dict(orientation='h',y=-.15,thickness=9,len=.9)),
        hovertemplate='(%{x}, %{y}) mm<br>%{marker.color:.3f} '+unit+'<extra></extra>'))
    if rings and d.flag.any():
        a=d[d.flag]
        fig.add_scatter(x=a.x_mm,y=a.y_mm,mode='markers',marker=dict(symbol='circle-open',color=navy,size=23,line_width=2),hoverinfo='skip')
    fig.update_layout(showlegend=False)
    fig.add_shape(type='circle',x0=-102,x1=102,y0=-102,y1=102,line_color='#c6d3dc',line_width=1,layer='below')
    fig.update_xaxes(range=[-110,110],visible=False,constrain='domain')
    fig.update_yaxes(range=[-110,110],visible=False,scaleanchor='x',scaleratio=1,constrain='domain')
    plot(fig,title+'  ·  '+unit,370,dict(t=48,b=58,l=10,r=10))
d=pred[pred.target==target].sort_values(['lot','wafer_number']).copy()
d['estimate']=d[strategy+'_nm']
d['error']=d.estimate-d.actual_nm
s=stats[(stats.target==target)&(stats.strategy==strategy)].iloc[0]
st.markdown('<div class="over">PLASMAIQ &nbsp; / &nbsp; '+('STEP 29' if page in [pages[i] for i in [0,2,5,6]] else 'EXPERIMENTAL DATA')+'</div>',unsafe_allow_html=True)
st.title(page)
def parity():
    p=go.Figure()
    lo=min(d.actual_nm.min(),d.estimate.min())/1000
    hi=max(d.actual_nm.max(),d.estimate.max())/1000
    p.add_scatter(x=[lo,hi],y=[lo,hi],mode='lines',line=dict(color='#879baa',dash='dot'),hoverinfo='skip')
    p.add_scatter(x=d.actual_nm/1000,y=d.estimate/1000,mode='markers',text=d.wafer_id,customdata=d.error,
        marker=dict(size=10,color=teal,opacity=.84,line_color='white',line_width=.7),
        hovertemplate='%{text}<br>Measured %{x:.4f} µm<br>Predicted %{y:.4f} µm<br>Error %{customdata:+.1f} nm<extra></extra>')
    p.update_layout(showlegend=False,xaxis_title='Measured (µm)',yaxis_title='Predicted (µm)')
    plot(p,'Held-out predictions')
if page in [pages[0],pages[2]]:
    st.caption(targets[target]+'   /   '+methods[strategy]+'   •   Each prediction excludes its entire lot from training and tuning.')
    metrics(('Mean absolute error',f'{s.MAE_nm:.2f} nm'),('RMSE',f'{s.RMSE_nm:.2f} nm'),('R²',f'{s.R2:.4f}'),('Largest error',f'{s.max_nm:.1f} nm'))
    if page==pages[0]:
        a,b=st.columns([1.45,1])
        with a: parity()
        with b:
            flagged=sites[sites.flag].sort_values('score',ascending=False)
            sample=flagged.iloc[0].wafer_id
            mapview(sites[sites.wafer_id==sample].assign(local_nm=lambda x:1000*x.local_delta_um),'local_nm','Local deviation','local',True)
        st.caption(f'Left · Dashed line indicates perfect agreement.   Right · {sample}, Step 26. Ring marks the highest review score. Colors saturate at ±300 nm.')
        st.subheader('Spatial review queue')
        st.dataframe(flagged[['wafer_id','lot','x_mm','y_mm','measured_um','score']].round(3),hide_index=True,width='stretch')
        st.caption('Two measurements warrant inspection. The statistical screen requires measured depths and does not establish a defect.')
    else:
        parity()
        lim=st.slider('Show absolute errors at or above (nm)',0,700,0,10)
        tab=d[d.error.abs()>=lim][['wafer_id','lot','actual_nm','estimate','error']].rename(columns={'estimate':'prediction_nm','error':'signed_error_nm'})
        st.dataframe(tab.round(2),hide_index=True,width='stretch')
        export(tab,'metrology')
elif page==pages[1]:
    st.caption('96 runs  /  313,169 samples  •  Decoded NetCDF traces, including eight runs without paired metrology.')
    wid=st.selectbox('Process run',runs.wafer_id.tolist())
    t=trace(wid)
    channels=st.multiselect('Channels (up to four)',t.columns[1:].tolist(),default=['SourceRFLoadPower','Pressure'],max_selections=4,key=wid)
    bounds=st.slider('Sample window',0,len(t)-1,(0,len(t)-1),key='range'+wid)
    t=t.iloc[bounds[0]:bounds[1]+1]
    st.caption('Time relative to first recorded timestamp. Values use native units. Drag to zoom or double-click to reset.')
    for c in channels:
        fig=go.Figure(go.Scatter(x=t.elapsed,y=t[c],mode='lines',line=dict(color=teal,width=1.35)))
        fig.update_layout(xaxis_title='Elapsed time (s)')
        plot(fig,c,270)
    export(t[['elapsed']+channels],wid+'_traces')
elif page in [pages[3],pages[4]]:
    review=page==pages[4]
    if review:
        cutoff=st.slider('Minimum review score',4,10,6)
        flags=sites[sites.score>=cutoff].sort_values('score',ascending=False)
        metrics(('Sites flagged',len(flags)),('Wafers flagged',flags.wafer_id.nunique()),('Share of squared error',f'{flags.SSE_pct.sum():.2f}%'))
        st.caption('Step 26 compares the site with its historical location and nearby measurements. Both robust scores must exceed or equal the cutoff in the same direction. Error share uses the Step 25 wafer-order shape model.')
        ids=flags.wafer_id.unique().tolist()
    else:
        ids=sorted(sites.wafer_id.unique())
        st.caption('Step 24 / 25 maps use the Step 21 mean-depth prediction and wafer-position shape. Step 29 was evaluated separately.')
    wid=st.selectbox('Wafer',ids,index=0 if review else ids.index('2024-08-01_03'))
    a=sites[sites.wafer_id==wid].copy()
    a['local_nm']=a.local_delta_um*1000
    if review: a['flag']=a.score>=cutoff
    if not review:
        metrics(('Lot',int(a.lot.iloc[0])),('Sites',len(a)),('Map MAE',f'{a.order_err_nm.abs().mean():.1f} nm'),('Max |error|',f'{a.order_err_nm.abs().max():.1f} nm'))
    cols=st.columns(3)
    with cols[0]:mapview(a,'measured_um','Measured',rings=review)
    with cols[1]:
        if review:mapview(a,'local_nm','Local deviation','local',True)
        else:mapview(a,'order_pred_um','Predicted')
    with cols[2]:mapview(a,'order_err_nm','Prediction error','error',review)
    st.caption('Hover for exact values. Depth colors span 38–53 µm. Error is predicted minus measured, clipped visually at ±500 nm. Local deviation saturates at ±300 nm.')
    if review:
        st.subheader('All flagged measurements')
        a=flags
    tab=a[['wafer_id','x_mm','y_mm','measured_um','order_pred_um','order_err_nm','local_delta_um','score','flag']]
    st.dataframe(tab.round(4),hide_index=True,width='stretch')
    export(tab,'flagged_sites' if review else wid+'_sites')
elif page==pages[5]:
    st.caption(targets[target]+'  •  Same 88 wafers, 10 outer lots and four model families.')
    a=stats[stats.target==target].copy()
    fig=go.Figure(go.Bar(x=a.MAE_nm,y=a.strategy.map(methods),orientation='h',marker_color=[teal if k==strategy else '#adc3d0' for k in a.strategy],text=a.MAE_nm.round(2),textposition='auto'))
    plot(fig,'Mean absolute error (nm)  ·  lower is better',300)
    st.caption('Original searches three feature sets. Expanded adds ten RF features to each. Optional RF searches both pools. Fixed 58 and 68 restrict the input set while tuning the model.')
    st.dataframe(a[['strategy','MAE_nm','RMSE_nm','R2','macro_MAE_nm','max_nm']].round(4),hide_index=True,width='stretch')
    st.subheader('Selected configuration by test lot')
    detail=choices[(choices.target==target)&(choices.strategy==strategy)]
    st.dataframe(detail[['lot','family','features','parameter','n_inputs','inner_MAE_nm','outer_MAE_nm']].round(2),hide_index=True,width='stretch')
    st.caption('Parameter is alpha for Ridge and Huber, alpha / L1 ratio for Elastic Net, or component count for PLS. These are development estimates on a repeatedly studied cohort.')
    export(detail,'model_choices')
else:
    a=lots[lots.target==target]
    ref='full58' if strategy=='full68' else ('expanded' if strategy=='original' else 'original')
    fig=go.Figure()
    for key,color in [(ref,'#9db2c3'),(strategy,teal)]:
        fig.add_bar(x=a.lot,y=a[key],name=methods[key],marker_color=color)
    fig.update_layout(yaxis_title='MAE (nm)',xaxis_dtick=1)
    plot(fig,targets[target]+'  /  Error by held-out lot')
    lot=st.selectbox('Inspect lot',a.lot.tolist())
    subset=d[d.lot==lot]
    fig=go.Figure()
    for field,name,color in [('actual_nm','Measured',navy),('estimate','Predicted',orange)]:
        fig.add_scatter(x=subset.wafer_number,y=subset[field]/1000,mode='lines+markers',name=name,line_color=color)
    fig.update_layout(yaxis_title='Depth metric (µm)',xaxis_title='Wafer position',xaxis_dtick=1)
    plot(fig,f'Lot {lot}  /  {methods[strategy]}')
    export(a,'lot_errors')
