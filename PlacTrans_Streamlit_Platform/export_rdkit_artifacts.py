# Execute inside the trained RDKit notebook:
# exec(open('export_rdkit_artifacts.py',encoding='utf-8').read(),globals())
from pathlib import Path
import json, joblib, numpy as np, pandas as pd
ART=Path('artifacts'); ART.mkdir(exist_ok=True)

def df_pick(names,nf,nr):
    for n in names:
        x=globals().get(n)
        if isinstance(x,pd.DataFrame) and x.shape==(nr,nf):
            print('Using',n,x.shape); return x.copy()
    raise NameError(f'找不到{nr}×{nf} DataFrame：{names}')
model=globals().get('best_estimator_GA')
if model is None or not hasattr(model,'classes_'): raise NameError('缺少已拟合的best_estimator_GA')
Xtr=df_pick(['X_train_selected','X_train'],75,302); Xte=df_pick(['X_test_selected','X_test'],75,76)
features=list(model.feature_names_in_) if hasattr(model,'feature_names_in_') else list(Xtr.columns)
if len(features)!=75 or len(set(features))!=75: raise ValueError('RDKit特征必须为75个且不重复')
if list(Xtr.columns)!=features or list(Xte.columns)!=features:
    raise ValueError('训练集/测试集列顺序必须与模型拟合时完全一致；请先核对，不要静默重排SHAP矩阵。')
if getattr(model,'n_features_in_',75)!=75: raise ValueError('模型n_features_in_不是75')
if not np.isfinite(Xtr.to_numpy(float)).all() or not np.isfinite(Xte.to_numpy(float)).all(): raise ValueError('RDKit矩阵有NaN/inf')
sv=np.asarray(globals()['shap_values_class1_2'],dtype=float)
if sv.shape!=Xte.shape: raise ValueError(f'SHAP维度{sv.shape}不等于测试集{Xte.shape}')
classes=list(model.classes_); ci=classes.index(1)
base=None
for en in ['explainer','explainer2']:
    e=globals().get(en)
    if e is not None and hasattr(e,'expected_value'):
        ev=np.asarray(e.expected_value,dtype=float).reshape(-1)
        if ev.size==1: base=float(ev[0])
        elif ev.size==len(classes): base=float(ev[ci])
        if base is not None: break
if base is None: raise ValueError('请保留TreeExplainer对象explainer或explainer2以导出class-1基线')
imp=pd.DataFrame({'Feature':features,'Mean_abs_SHAP':np.abs(sv).mean(axis=0)}).sort_values('Mean_abs_SHAP',ascending=False)
joblib.dump(model,ART/'RDKit_GA_BRF.joblib',compress=3)

def merge_json(file,key,value):
    p=ART/file; d=json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}; d[key]=value; p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
merge_json('feature_names.json','rdkit_features',features)
merge_json('shap_config.json','rdkit',{'explainer':'TreeExplainer','class_of_interest':1,'base_value_class1':base,'preprocessing':'raw model-input RDKit descriptors; no scaler'})
merge_json('model_metadata.json','RDKit_GA_BRF',{'n_features':75,'n_train':302,'n_test':76,'classes':[int(x) for x in classes],'feature_order':features})
imp.to_csv(ART/'RDKit_GA_BRF_global_importance.csv',index=False)
print('RDKit artifacts saved. Top5:',imp.Feature.head(5).tolist(),'base:',base)
