# Execute inside the trained MACCS notebook:
# exec(open('export_maccs_artifacts.py',encoding='utf-8').read(),globals())
from pathlib import Path
import json, joblib, numpy as np, pandas as pd
ART=Path('artifacts'); ART.mkdir(exist_ok=True)

def df_pick(names,nf,nr):
    for n in names:
        x=globals().get(n)
        if isinstance(x,pd.DataFrame) and x.shape==(nr,nf):
            print('Using',n,x.shape); return x.copy()
    raise NameError(f'找不到{nr}×{nf} DataFrame：{names}')
model=globals().get('best_estimator_eec')
if model is None or not hasattr(model,'classes_'): raise NameError('缺少已拟合的best_estimator_eec')
Xtr=df_pick(['X_train','X_train_selected'],70,302); Xte=df_pick(['X_test','X_test_selected'],70,76)
features=list(Xtr.columns)
if len(set(features))!=70 or not all(str(x).startswith('MACCS_') for x in features): raise ValueError('MACCS特征名/数量不正确')
if hasattr(model,'feature_names_in_') and list(model.feature_names_in_)!=features: raise ValueError('模型特征顺序与X_train不一致')
if not np.isfinite(Xtr.to_numpy(float)).all() or not np.isfinite(Xte.to_numpy(float)).all(): raise ValueError('MACCS矩阵有NaN/inf')
if not np.isin(Xtr.to_numpy(),[0,1]).all() or not np.isin(Xte.to_numpy(),[0,1]).all(): raise ValueError('MACCS必须为0/1')
sv=np.asarray(globals()['shap_values_eec'],dtype=float)
if sv.shape!=Xte.shape: raise ValueError(f'SHAP维度{sv.shape}不等于测试集{Xte.shape}')
if 'BASE_VALUE_EEC' in globals(): base=float(np.asarray(globals()['BASE_VALUE_EEC']).reshape(-1)[0])
elif 'explainer_eec' in globals(): base=float(np.asarray(globals()['explainer_eec'].expected_value).reshape(-1)[0])
else: raise NameError('缺少BASE_VALUE_EEC或explainer_eec')
imp=pd.DataFrame({'Feature':features,'Mean_abs_SHAP':np.abs(sv).mean(axis=0)}).sort_values('Mean_abs_SHAP',ascending=False)
joblib.dump(model,ART/'MACCS_GA_EEC.joblib',compress=3)
Xtr.astype(np.uint8).to_csv(ART/'MACCS_GA_EEC_background.csv',index=False)

def merge_json(file,key,value):
    p=ART/file; d=json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}; d[key]=value; p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
merge_json('feature_names.json','maccs_features',features)
merge_json('shap_config.json','maccs',{'explainer':'KernelExplainer','class_of_interest':1,'base_value_class1':base,'background_samples':302,'nsamples':2188,'l1_reg':0.0,'link':'identity'})
merge_json('model_metadata.json','MACCS_GA_EEC',{'n_features':70,'n_train':302,'n_test':76,'classes':[int(x) for x in model.classes_],'feature_order':features})
imp.to_csv(ART/'MACCS_GA_EEC_global_importance.csv',index=False)
print('MACCS artifacts saved. Top5:',imp.Feature.head(5).tolist(),'base:',base)
