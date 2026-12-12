import os, json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import joblib

BASE=os.path.dirname(__file__); ART=os.path.join(BASE,'artifacts')
MODEL=joblib.load(os.path.join(ART,'model.joblib'))
SCHEMA=joblib.load(os.path.join(ART,'schema.joblib'))
META=json.load(open(os.path.join(ART,'metadata.json')))
FEATURES=SCHEMA['feature_cols']; THRESHOLD=SCHEMA['threshold']

st.set_page_config(page_title='Machine Failure Early Warning',page_icon='⚙️',layout='wide')
st.markdown('''<style>
.block-container{padding-top:2rem}.hero{padding:1.5rem 2rem;border-radius:18px;background:linear-gradient(120deg,#0f172a,#1d4ed8);color:white;margin-bottom:1.2rem}.hero h1{margin:0}.muted{color:#64748b}.status{padding:1rem;border-radius:14px;font-size:1.2rem;font-weight:700}
</style>''',unsafe_allow_html=True)

st.sidebar.title('Navigation')
page=st.sidebar.radio('Go to',['Live Early Warning','Data & EDA','Model Evaluation','About the Project'])

@st.cache_data
def load_train():
    cols=['engine_id','cycle','setting_1','setting_2','setting_3']+[f'sensor_{i}' for i in range(1,22)]
    df=pd.read_csv(os.path.join(BASE,'train_FD001.txt'),sep=r'\s+',header=None,names=cols)
    mx=df.groupby('engine_id')['cycle'].transform('max'); df['RUL']=mx-df['cycle']; df['early_warning']=(df.RUL<=THRESHOLD).astype(int)
    return df

df=load_train()

if page=='Live Early Warning':
    st.markdown('<div class="hero"><h1>Machine Failure Early Warning</h1><p>Predict whether a turbofan engine is within 30 cycles of failure.</p></div>',unsafe_allow_html=True)
    c1,c2,c3=st.columns(3); c1.metric('Best model',META['best_model']); c2.metric('Test ROC-AUC',f"{META['results'][META['best_model']]['roc_auc']:.3f}"); c3.metric('Warning threshold',f'{THRESHOLD} cycles')
    st.info('This is a decision-support prototype based on NASA C-MAPSS FD001. It is not a certified aviation safety system.')
    st.subheader('Enter an engine snapshot')
    st.caption('Use the defaults (training medians) for a quick demo, or provide values from a sensor system. Engine ID is intentionally not used by the model.')
    med=df[FEATURES].median(); q1=df[FEATURES].quantile(.01); q99=df[FEATURES].quantile(.99)
    left,right=st.columns(2); values={}
    for i,f in enumerate(FEATURES):
        target=left if i%2==0 else right
        step=0.001 if abs(med[f])<1 else 0.1
        values[f]=target.number_input(f, value=float(med[f]), min_value=float(q1[f]), max_value=float(q99[f]), step=step, format='%.5f')
    if st.button('Run early-warning prediction',type='primary',use_container_width=True):
        row=pd.DataFrame([values])[FEATURES]
        prob=float(MODEL.predict_proba(row)[0,1]); label=int(prob>=0.5)
        if label:
            st.markdown(f'<div class="status" style="background:#fee2e2;color:#991b1b">EARLY WARNING: elevated failure risk — probability {prob:.1%}</div>',unsafe_allow_html=True)
            st.warning('Recommended action: inspect the engine, review recent maintenance history, and schedule a controlled intervention. The probability is not a calibrated RUL estimate.')
        else:
            st.markdown(f'<div class="status" style="background:#dcfce7;color:#166534">NORMAL RANGE: no early warning — probability {prob:.1%}</div>',unsafe_allow_html=True)
        st.subheader('Local explanation')
        delta=(row.iloc[0]-med).abs().sort_values(ascending=False).head(8)
        expl=pd.DataFrame({'feature':delta.index,'absolute distance from training median':delta.values})
        st.plotly_chart(px.bar(expl,x='absolute distance from training median',y='feature',orientation='h',title='Inputs most different from the training median'),use_container_width=True)
        st.caption('Local explanation is a similarity-based diagnostic aid: it highlights unusual inputs, not causal effects.')

elif page=='Data & EDA':
    st.title('Data understanding and exploratory analysis')
    a,b,c,d=st.columns(4); a.metric('Rows',f"{len(df):,}"); b.metric('Engines',df.engine_id.nunique()); c.metric('Features',len(FEATURES)); d.metric('Duplicates removed',META['duplicates_removed'])
    st.write('NASA C-MAPSS FD001 is a multivariate run-to-failure simulation. The target is derived as RUL <= 30 cycles. Engine IDs are grouping identifiers and are excluded from the model.')
    tabs=st.tabs(['Class balance','RUL distribution','Sensor distributions','Correlation'])
    imgs=['class_balance.png','rul_distribution.png','sensor_boxplots.png','correlation_heatmap.png']
    for tab,img in zip(tabs,imgs):
        with tab: st.image(os.path.join(ART,img),use_container_width=True)
    st.subheader('Quality checks')
    st.dataframe(pd.DataFrame({'column':df.columns,'dtype':df.dtypes.astype(str),'missing':df.isna().sum().values,'unique':df.nunique().values}),use_container_width=True,hide_index=True)
    st.write('Top IQR outlier counts are documented and visualized rather than automatically deleted because extreme sensor values may represent degradation.')

elif page=='Model Evaluation':
    st.title('Model comparison, errors, and explainability')
    st.dataframe(pd.DataFrame(META['results']).T.style.format('{:.3f}'),use_container_width=True)
    st.image(os.path.join(ART,'roc_curves.png'),use_container_width=True)
    c1,c2=st.columns(2); c1.image(os.path.join(ART,'confusion_matrix.png'),use_container_width=True); c2.image(os.path.join(ART,'feature_importance.png'),use_container_width=True)
    st.subheader('Validation design')
    st.write('The split is grouped by engine ID, so no engine contributes rows to both train and test. Preprocessing is inside each model pipeline. The tuned random forest uses grouped 4-fold cross-validation and optimizes F1 on the training data only. Recall is emphasized because missed warnings can be more costly than extra inspections.')

else:
    st.title('About the project')
    st.markdown(open(os.path.join(BASE,'report.md')).read())
    st.markdown('### Dataset source')
    st.markdown('[NASA C-MAPSS Jet Engine Simulated Data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data)')
    st.markdown('### Reproducible launch')
    st.code('pip install -r requirements.txt\npython train_model.py\nstreamlit run app.py --server.port 8501',language='bash')
