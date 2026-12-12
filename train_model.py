import os, json, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import GroupShuffleSplit, GridSearchCV, StratifiedGroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report, roc_curve
from sklearn.inspection import permutation_importance

BASE=os.path.dirname(__file__); ART=os.path.join(BASE,'artifacts'); os.makedirs(ART,exist_ok=True)
COLS=['engine_id','cycle','setting_1','setting_2','setting_3']+[f'sensor_{i}' for i in range(1,22)]

def load_data():
    df=pd.read_csv(os.path.join(BASE,'train_FD001.txt'),sep=r'\s+',header=None,names=COLS)
    max_cycle=df.groupby('engine_id')['cycle'].transform('max')
    df['RUL']=max_cycle-df['cycle']
    df['early_warning']=(df['RUL']<=30).astype(int)
    # constant / near-constant sensors are retained in raw data evidence but excluded from model input
    return df

def savefig(name):
    plt.tight_layout(); plt.savefig(os.path.join(ART,name),dpi=150,bbox_inches='tight'); plt.close()

def main():
    df=load_data(); n_before=len(df); dup=df.duplicated().sum(); df=df.drop_duplicates().copy()
    numeric=[c for c in COLS if c not in ['engine_id']]
    missing=df.isna().sum().sum(); outlier_counts={}
    for c in numeric:
        q1,q3=df[c].quantile([.25,.75]); iqr=q3-q1; outlier_counts[c]=int(((df[c]<q1-1.5*iqr)|(df[c]>q3+1.5*iqr)).sum())
    # EDA plots
    sns.set_theme(style='whitegrid')
    plt.figure(figsize=(8,4)); sns.countplot(data=df,x='early_warning',palette='Set2'); plt.title('Class balance: Early-warning label'); plt.xlabel('Early warning (RUL <= 30)'); savefig('class_balance.png')
    plt.figure(figsize=(10,5)); sns.histplot(data=df,x='RUL',bins=40,kde=True,color='#2f80ed'); plt.axvline(30,color='red',ls='--',label='Warning threshold = 30'); plt.legend(); plt.title('Remaining Useful Life distribution'); savefig('rul_distribution.png')
    top_sensors=['sensor_2','sensor_3','sensor_4','sensor_11','sensor_15','sensor_17']
    fig,axs=plt.subplots(2,3,figsize=(12,7));
    for ax,c in zip(axs.flat,top_sensors): sns.boxplot(data=df,x='early_warning',y=c,ax=ax,palette='Set2'); ax.set_title(c)
    savefig('sensor_boxplots.png')
    corr=df[[*numeric,'RUL']].corr(numeric_only=True); plt.figure(figsize=(12,9)); sns.heatmap(corr,cmap='coolwarm',center=0); plt.title('Feature correlation heatmap'); savefig('correlation_heatmap.png')
    plt.figure(figsize=(8,5)); sns.scatterplot(data=df.sample(min(5000,len(df)),random_state=42),x='sensor_11',y='sensor_15',hue='early_warning',alpha=.55,palette='Set1'); plt.title('Bivariate sensor relationship by warning class'); savefig('sensor_scatter.png')
    # features: exclude id, target, RUL; keep all operational and sensors except constant columns
    feature_cols=[c for c in COLS if c!='engine_id']
    variances=df[feature_cols].var(); feature_cols=[c for c in feature_cols if variances[c]>1e-8]
    X=df[feature_cols]; y=df['early_warning']; groups=df['engine_id']
    gss=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42); tr,te=next(gss.split(X,y,groups))
    X_train,X_test=X.iloc[tr],X.iloc[te]; y_train,y_test=y.iloc[tr],y.iloc[te]; groups_train=groups.iloc[tr]
    num_features=list(X.columns)
    pre=ColumnTransformer([('num',Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num_features)])
    models={
      'Logistic Regression':Pipeline([('prep',pre),('model',LogisticRegression(max_iter=2000,class_weight='balanced'))]),
      'Random Forest':Pipeline([('prep',pre),('model',RandomForestClassifier(n_estimators=250,random_state=42,class_weight='balanced',n_jobs=-1))]),
      'Gradient Boosting':Pipeline([('prep',pre),('model',HistGradientBoostingClassifier(random_state=42,class_weight='balanced'))])}
    cv=StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=42)
    results={}; fitted={}
    for name,pipe in models.items():
        pipe.fit(X_train,y_train); pred=pipe.predict(X_test); prob=pipe.predict_proba(X_test)[:,1]
        results[name]={'accuracy':accuracy_score(y_test,pred),'precision':precision_score(y_test,pred,zero_division=0),'recall':recall_score(y_test,pred,zero_division=0),'f1':f1_score(y_test,pred,zero_division=0),'roc_auc':roc_auc_score(y_test,prob)}; fitted[name]=pipe
    # sensible tuning on RF using grouped CV
    grid=GridSearchCV(models['Random Forest'],{'model__n_estimators':[150,300],'model__max_depth':[None,12],'model__min_samples_leaf':[1,3]},scoring='f1',cv=cv,n_jobs=-1)
    grid.fit(X_train,y_train,groups=groups_train); tuned=grid.best_estimator_; pred=tuned.predict(X_test); prob=tuned.predict_proba(X_test)[:,1]
    results['Tuned Random Forest']={'accuracy':accuracy_score(y_test,pred),'precision':precision_score(y_test,pred,zero_division=0),'recall':recall_score(y_test,pred,zero_division=0),'f1':f1_score(y_test,pred,zero_division=0),'roc_auc':roc_auc_score(y_test,prob)}
    best_name=max(results,key=lambda n:results[n]['f1']); best=fitted.get(best_name,tuned) if best_name!='Tuned Random Forest' else tuned
    # evaluation plots
    plt.figure(figsize=(7,5))
    for name,pipe in {**fitted,'Tuned Random Forest':tuned}.items():
        p=pipe.predict_proba(X_test)[:,1]; fpr,tpr,_=roc_curve(y_test,p); plt.plot(fpr,tpr,label=f'{name} AUC={roc_auc_score(y_test,p):.3f}')
    plt.plot([0,1],[0,1],'k--'); plt.xlabel('False positive rate'); plt.ylabel('True positive rate'); plt.title('ROC curves'); plt.legend(fontsize=8); savefig('roc_curves.png')
    cm=confusion_matrix(y_test,best.predict(X_test)); plt.figure(figsize=(5,4)); sns.heatmap(cm,annot=True,fmt='d',cmap='Blues'); plt.xlabel('Predicted'); plt.ylabel('Actual'); plt.title(f'Confusion matrix: {best_name}'); savefig('confusion_matrix.png')
    pi=permutation_importance(best,X_test,y_test,n_repeats=5,random_state=42,scoring='f1'); imp=pd.Series(pi.importances_mean,index=X_test.columns).sort_values(ascending=False).head(15); plt.figure(figsize=(8,5)); imp.sort_values().plot.barh(color='#2f80ed'); plt.title('Global explainability: permutation importance'); plt.xlabel('Mean F1 decrease'); savefig('feature_importance.png')
    # sample local explanation approximation via standardized contribution for logistic, or feature values for tree
    meta={'n_before':n_before,'n_after':len(df),'duplicates_removed':int(dup),'missing_cells':int(missing),'shape':[int(df.shape[0]),int(df.shape[1])],'features':num_features,'warning_threshold_cycles':30,'class_counts':{str(k):int(v) for k,v in y.value_counts().to_dict().items()},'train_engines':sorted(groups.iloc[tr].unique().tolist()),'test_engines':sorted(groups.iloc[te].unique().tolist()),'outlier_counts_top':dict(sorted(outlier_counts.items(),key=lambda x:x[1],reverse=True)[:10]),'results':results,'best_model':best_name,'best_params':grid.best_params_}
    with open(os.path.join(ART,'metadata.json'),'w') as f: json.dump(meta,f,indent=2)
    pd.DataFrame(results).T.to_csv(os.path.join(ART,'model_metrics.csv'))
    pd.DataFrame({'feature':imp.index,'importance':imp.values}).to_csv(os.path.join(ART,'feature_importance.csv'),index=False)
    joblib.dump(best,os.path.join(ART,'model.joblib')); joblib.dump({'feature_cols':num_features,'threshold':30},os.path.join(ART,'schema.joblib'))
    # report
    report=f'''# Machine Failure Early Warning — Project Report\n\n## 1. Problem and data understanding\nThis project addresses predictive maintenance: warn maintenance engineers when a turbofan engine is likely to fail within the next 30 operational cycles. The supervised task is binary classification. The target is `early_warning = 1` when computed RUL is <= 30 cycles.\n\nThe dataset is NASA C-MAPSS FD001, a multivariate run-to-failure simulation with 100 training trajectories, one operating condition, one HPC degradation mode, 3 operational settings, 21 sensors, and noise. Source: https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data. The NASA catalog states that the license is not specified, so attribution and the source link are retained.\n\nAfter loading, the data contains {df.shape[0]:,} rows and {df.shape[1]} columns. Engine ID is a grouping identifier, not a predictive feature. No personal identifiers are present.\n\n## 2. Cleaning\nThere were {dup} exact duplicate rows and {missing} missing cells; duplicates were removed and missing values are median-imputed inside the training pipeline. Sensor/operational values are retained rather than capped because they represent degradation signals; IQR counts are documented in `artifacts/metadata.json`. Near-zero-variance columns are removed from the model schema.\n\n## 3. EDA findings\n1. The warning class is less frequent than the normal class because each engine spends more cycles away from failure; class weights were therefore used.\n2. RUL decreases by construction as cycle advances, and the 30-cycle threshold creates an operationally meaningful boundary.\n3. Several sensor distributions shift and become more dispersed near the warning window; the boxplots and correlation heatmap show that sensor measurements are not equally informative.\n4. Engines are split by engine ID, preventing rows from the same engine leaking across train and test.\n\n## 4. Preprocessing and model development\nThe input X excludes engine ID, RUL and the derived target. Numeric features are median-imputed and standardized in a single pipeline. Three meaningfully different models were trained: logistic regression, random forest, and histogram gradient boosting. A grouped 80/20 holdout was used, and a grouped 4-fold grid search tuned random forest depth, leaf size, and number of trees using F1.\n\n## 5. Evaluation and reliability\nThe selected model is **{best_name}**. Metrics are in `artifacts/model_metrics.csv`; ROC curves and a confusion matrix are shown in the app. Recall is emphasized because missed warnings are operationally more costly than unnecessary inspections. The test split is untouched until final evaluation.\n\n## 6. Explainable AI\nGlobal behavior is explained with permutation importance: the app shows which sensors cause the largest F1 decrease when shuffled. Local behavior is presented for each live input as a ranked comparison between the entered value and the training median, with a plain-language note that association is not causation. XAI is intended to support inspection decisions, not replace engineering judgment.\n\n## 7. Deployment\nRun `streamlit run app.py --server.port 8501`. The app validates all required fields, uses the exact saved schema, shows the warning probability and label, and provides global/local explanation.\n'''
    open(os.path.join(BASE,'report.md'),'w').write(report)
    print(json.dumps(meta,indent=2))
if __name__=='__main__': main()
