# -*- coding: utf-8 -*-
"""PlacTrans: explainable prediction of chemical placental transfer."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import shap
from rdkit.Chem import Draw
from featurizers import parse_smiles, rdkit_features, maccs_features
from shap_utils import tree_shap_one, kernel_shap_one, waterfall_top5

ART = Path(__file__).resolve().parent / "artifacts"
st.set_page_config(page_title="PlacTrans", page_icon="🧬", layout="wide")

@st.cache_resource(show_spinner="Loading PlacTrans models...")
def load_assets():
    import joblib
    required = ["RDKit_GA_BRF.joblib", "MACCS_GA_EEC.joblib", "feature_names.json",
                "shap_config.json", "RDKit_GA_BRF_global_importance.csv",
                "MACCS_GA_EEC_global_importance.csv", "MACCS_GA_EEC_background.csv"]
    missing = [x for x in required if not (ART/x).is_file()]
    if missing:
        raise FileNotFoundError("缺少模型文件：" + ", ".join(missing))
    models = {"rdkit":joblib.load(ART/"RDKit_GA_BRF.joblib"),
              "maccs":joblib.load(ART/"MACCS_GA_EEC.joblib")}
    features = json.loads((ART/"feature_names.json").read_text(encoding="utf-8"))
    config = json.loads((ART/"shap_config.json").read_text(encoding="utf-8"))
    importance = {"rdkit":pd.read_csv(ART/"RDKit_GA_BRF_global_importance.csv"),
                  "maccs":pd.read_csv(ART/"MACCS_GA_EEC_global_importance.csv")}
    background = pd.read_csv(ART/"MACCS_GA_EEC_background.csv")
    if len(features.get("rdkit_features", [])) != 75: raise ValueError("RDKit特征数不是75。")
    if len(features.get("maccs_features", [])) != 70: raise ValueError("MACCS特征数不是70。")
    if background.shape != (302,70): raise ValueError(f"MACCS背景数据维度应为302×70，当前{background.shape}。")
    return models, features, config, importance, background

@st.cache_resource(show_spinner=False)
def get_tree_explainer(_model):
    return shap.TreeExplainer(_model)

def predict(model, X):
    classes=list(model.classes_)
    if 1 not in classes: raise ValueError(f"模型类别中没有1：{classes}")
    idx=classes.index(1)
    if hasattr(model,"feature_names_in_") and list(X.columns)!=list(model.feature_names_in_):
        raise ValueError("输入特征名称或顺序与拟合模型不一致。")
    return int(model.predict(X)[0]), float(model.predict_proba(X)[0,idx])

def label_text(y):
    return "High placental transfer (Class 1)" if int(y)==1 else "Low / limited placental transfer (Class 0)"

def result_card(name, label, score):
    st.markdown(f"**{name}**")
    if int(label) == 1:
        st.error(label_text(label))
    else:
        st.success(label_text(label))
    st.metric("Model-estimated P(Class 1)", f"{score:.1%}")
    st.progress(float(np.clip(score,0,1)))
    st.caption("模型输出分数；除非另行完成概率校准验证，否则不应视为校准后的临床概率。")

try:
    models, feature_names, shap_config, importance, maccs_background = load_assets()
except Exception as exc:
    st.title("PlacTrans")
    st.error("模型文件尚未导出或不完整。")
    st.code(str(exc))
    st.info("请分别在RDKit与MACCS模型Notebook运行两个导出脚本，再将artifacts文件夹上传到仓库。")
    st.stop()

rdkit_model, maccs_model = models["rdkit"], models["maccs"]
rd_names, mac_names = feature_names["rdkit_features"], feature_names["maccs_features"]

st.sidebar.title("PlacTrans")
page = st.sidebar.radio("Navigation", ["Home", "Single prediction", "Batch prediction", "Global SHAP", "About / limitations"])
st.sidebar.caption("Explainable chemical placental-transfer prediction")

if page == "Home":
    st.title("PlacTrans")
    st.subheader("An explainable machine-learning platform for predicting chemical placental transfer")
    c1,c2=st.columns(2)
    c1.metric("RDKit_GA_BRF", "75 features", "Balanced Random Forest")
    c2.metric("MACCS_GA_EEC", "70 features", "Easy Ensemble Classifier")
    st.markdown("""
    Enter a single SMILES or upload a CSV to obtain independent predictions from both models.
    Local SHAP explanations are available on demand.

    **Class definitions**
    - Class 1: high / observed placental transfer under the operational endpoint used in the PlacTrans dataset.
    - Class 0: low / limited placental transfer under that endpoint.

    The two model outputs are displayed separately; no score averaging or consensus model is created.
    """)
    st.info("Placental transfer is not equivalent to fetal toxicity or clinical harm. A high-transfer prediction does not establish fetal risk; a low-transfer prediction does not establish pregnancy safety.")

elif page == "Single prediction":
    st.title("Single compound prediction")
    with st.form("single"):
        name=st.text_input("Compound name (optional)")
        smi=st.text_area("SMILES", height=100)
        go=st.form_submit_button("Predict", type="primary")
    if go:
        try:
            mol, canonical=parse_smiles(smi)
            Xr=rdkit_features(mol,rd_names); Xm=maccs_features(mol,mac_names)
            yr,pr=predict(rdkit_model,Xr); ym,pm=predict(maccs_model,Xm)
            st.session_state["case"]={"name":name or "Submitted compound","mol":mol,"canonical":canonical,"Xr":Xr,"Xm":Xm,"yr":yr,"pr":pr,"ym":ym,"pm":pm}
        except Exception as e: st.error(f"结构处理或预测失败：{e}")
    case=st.session_state.get("case")
    if case:
        st.markdown("---")
        st.subheader(case["name"])
        a,b=st.columns([1,2])
        with a:
            st.image(Draw.MolToImage(case["mol"],size=(360,260)),caption="RDKit molecular structure",width="stretch")
        with b:
            st.text_area("Canonical SMILES",case["canonical"],height=80,disabled=True)
            x,y=st.columns(2)
            with x:
                result_card("RDKit_GA_BRF",case["yr"],case["pr"])
            with y:
                result_card("MACCS_GA_EEC",case["ym"],case["pm"])
        st.markdown("---")
        st.subheader("Local SHAP explanation")
        choice=st.selectbox("Model",["RDKit_GA_BRF","MACCS_GA_EEC","Both"])
        if choice != "RDKit_GA_BRF":
            full_n = int(shap_config["maccs"]["nsamples"])
            quick = st.checkbox("Quick MACCS preview (256 samples, approximate)", value=False)
            budget = min(256, full_n) if quick else full_n
            st.caption(f"Kernel SHAP • {len(maccs_background)} background rows • nsamples={budget}. "
                       "Preview estimates may vary. Use full mode for analysis.")
        if st.button("Generate local SHAP",type="primary"):
            selected=["rdkit","maccs"] if choice=="Both" else (["rdkit"] if choice=="RDKit_GA_BRF" else ["maccs"])
            for key in selected:
                if key=="rdkit":
                    with st.spinner("Calculating Tree SHAP..."):
                        sv,base=tree_shap_one(rdkit_model,case["Xr"],get_tree_explainer(rdkit_model))
                    X=case["Xr"]; names=rd_names; imp=importance["rdkit"]; prob=case["pr"]; title="RDKit_GA_BRF"
                else:
                    bar = st.progress(0, text="Preparing MACCS Kernel SHAP…")
                    def report(done, total):
                        bar.progress(done / total, text=f"MACCS model evaluations: {done:,} / {total:,}")
                        print(f"MACCS Kernel SHAP: {done}/{total}", flush=True)
                    try:
                        print(f"MACCS Kernel SHAP start: nsamples={budget}", flush=True)
                        sv,base=kernel_shap_one(maccs_model,case["Xm"],maccs_background,mac_names,
                            nsamples=budget,l1_reg=shap_config["maccs"]["l1_reg"],progress=report)
                        print("MACCS Kernel SHAP complete", flush=True)
                    except Exception as exc:
                        import logging
                        logging.exception("MACCS Kernel SHAP failed")
                        st.error(f"MACCS Kernel SHAP failed ({type(exc).__name__}). See Manage app logs.")
                        continue
                    finally:
                        bar.empty()
                    X=case["Xm"]; names=mac_names; imp=importance["maccs"]; prob=case["pm"]; title="MACCS_GA_EEC" + (" (preview)" if quick else "")
                fig,table,fx=waterfall_top5(X.iloc[0],sv,names,imp,base,prob,title)
                st.markdown(f"#### {title}")
                st.pyplot(fig,width="stretch"); plt.close(fig)
                st.dataframe(table,width="stretch",hide_index=True)
                error=abs(fx-prob)
                st.caption(f"SHAP重构输出={fx:.4f}；模型P(Class 1)={prob:.4f}；绝对差值={error:.4f}。")
                if error>0.02: st.warning("SHAP重构值与模型分数差异较大，请谨慎解释并核查Kernel SHAP近似误差及保存的基线。")

elif page == "Batch prediction":
    st.title("Batch prediction")
    st.write("CSV需包含SMILES、Standardized_SMILES或Canonical_SMILES列。批量模式只预测，不自动计算SHAP。")
    uploaded=st.file_uploader("Upload CSV",type=["csv"])
    if uploaded:
        try:
            df=pd.read_csv(uploaded); st.dataframe(df.head(10),width="stretch")
            lower={str(c).strip().lower():c for c in df.columns}
            scol=next((lower[k] for k in ["smiles","standardized_smiles","canonical_smiles"] if k in lower),None)
            if scol is None: st.error("CSV缺少SMILES列。")
            elif len(df)>1000: st.error("单次最多处理1000个化合物。")
            elif st.button("Run batch prediction",type="primary"):
                rows=[]; bar=st.progress(0); status=st.empty()
                for i,(_,r) in enumerate(df.iterrows()):
                    nm=r.get("Name",r.get("Names",f"Compound_{i+1}")); sm=r[scol]
                    out={"Name":nm,"Input_SMILES":sm,"Canonical_SMILES":"","RDKit_Label":"","RDKit_P_Class1":np.nan,"MACCS_Label":"","MACCS_P_Class1":np.nan,"Status":"Error","Error":""}
                    try:
                        mol,can=parse_smiles(sm); Xr=rdkit_features(mol,rd_names); Xm=maccs_features(mol,mac_names)
                        yr,pr=predict(rdkit_model,Xr); ym,pm=predict(maccs_model,Xm)
                        out.update({"Canonical_SMILES":can,"RDKit_Label":label_text(yr),"RDKit_P_Class1":pr,"MACCS_Label":label_text(ym),"MACCS_P_Class1":pm,"Status":"Success","Error":""})
                    except Exception as e: out["Error"]=str(e)
                    rows.append(out); bar.progress((i+1)/len(df)); status.write(f"Processed {i+1}/{len(df)}")
                result=pd.DataFrame(rows)
                st.success(f"成功{(result.Status=='Success').sum()}条；失败{(result.Status=='Error').sum()}条。")
                st.dataframe(result,width="stretch",hide_index=True)
                st.download_button("Download CSV",result.to_csv(index=False).encode("utf-8-sig"),"PlacTrans_predictions.csv","text/csv")
        except Exception as e: st.error(f"CSV读取失败：{e}")

elif page == "Global SHAP":
    st.title("Global SHAP interpretation")
    tabs=st.tabs(["RDKit_GA_BRF","MACCS_GA_EEC"])
    for tab,key,title in [(tabs[0],"rdkit","RDKit_GA_BRF global feature importance"),(tabs[1],"maccs","MACCS_GA_EEC global feature importance")]:
        with tab:
            top=importance[key].sort_values("Mean_abs_SHAP",ascending=False).head(10)
            st.dataframe(top,width="stretch",hide_index=True)
            chart=top.sort_values("Mean_abs_SHAP",ascending=True).set_index("Feature")["Mean_abs_SHAP"]
            st.bar_chart(chart)

else:
    st.title("About and limitations")
    st.markdown("""
    **Models**
    - RDKit_GA_BRF: 75 GA-selected RDKit descriptors; local Tree SHAP.
    - MACCS_GA_EEC: 70 GA-selected MACCS keys; local Kernel SHAP.

    **Limitations**
    1. The platform predicts the operational binary placental-transfer endpoint, not fetal toxicity, teratogenicity, developmental outcome, or clinical safety.
    2. The two models are independent. Their scores are not averaged.
    3. Model scores should not be assumed to be calibrated probabilities unless separately validated.
    4. SHAP values explain model output and do not prove causality.
    5. Outputs are for research screening and prioritization, not a substitute for experimental or clinical evidence.
    6. Multi-component SMILES are rejected. The platform does not silently desalt, neutralize, select a fragment, or standardize tautomers.
    """)
    st.caption("PlacTrans | Research-use screening tool")
