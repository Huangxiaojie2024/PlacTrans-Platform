# PlacTrans Streamlit Platform

**PlacTrans: An explainable machine-learning platform for predicting chemical placental transfer**

Two independent, already-trained models are deployed:

- `RDKit_GA_BRF`: 75 GA-selected RDKit descriptors; local Tree SHAP.
- `MACCS_GA_EEC`: 70 GA-selected MACCS keys; local Kernel SHAP.

No model retraining or feature selection is performed online.

## 1. Export trained models

Run the RDKit exporter in the RDKit model notebook, where `best_estimator_GA`, `X_train_selected` (302×75), `X_test_selected` (76×75), `shap_values_class1_2`, and the fitted TreeExplainer are available:

```python
exec(open("export_rdkit_artifacts.py", encoding="utf-8").read(), globals())
```

Run the MACCS exporter in the MACCS model notebook, where `best_estimator_eec`, `X_train` (302×70), `X_test` (76×70), `shap_values_eec`, and `BASE_VALUE_EEC` or `explainer_eec` are available:

```python
exec(open("export_maccs_artifacts.py", encoding="utf-8").read(), globals())
```

**Run these in their respective model notebooks.** Do not use a notebook where `X_train` / `X_test` have been overwritten by the other feature representation. The scripts export fitted models and saved SHAP settings; they do not retrain.

The MACCS exporter stores all 302 training rows as the Kernel SHAP background. It preserves `nsamples=2188`, `l1_reg=0.0`, and `link='identity'`.

Run `write_deployment_requirements.py` in the model-training environment to pin the exact versions of NumPy, pandas, scikit-learn, imbalanced-learn, SHAP, RDKit, joblib and matplotlib.

## 2. Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app checks that the model artifacts exist and that feature dimensions are 75 and 70.

## 3. Streamlit Community Cloud

1. Create a GitHub repository, e.g. `PlacTrans`.
2. Upload this folder, including the completed `artifacts/` directory.
3. Check that `requirements.txt` pins the versions from the training environment.
4. In Streamlit Community Cloud, create an app from the repository and select `app.py` as the entry point.
5. After deployment, test known compounds from the held-out test set, including Midazolam and Saquinavir. Online scores should reproduce the notebook outputs before the URL is shared.

## 4. Feature-generation rules

- RDKit: use the saved 75 feature names in their exact fitted order. The current workflow uses the raw model-input descriptors; no scaler is applied.
- MACCS: generate the 167-position RDKit MACCS vector, exclude position 0, and name bits 1–166 as `MACCS_1` … `MACCS_166`; then select the saved 70 bits in exact model order.
- Multi-component SMILES are rejected rather than silently desalted or reduced to a fragment. If the original dataset's standardization pipeline applied additional operations, port those exact operations into `featurizers.py` before public release.

## 5. Scientific limitations

Class 1 and Class 0 refer to the operational placental-transfer endpoint used in the PlacTrans dataset. Transfer is not equivalent to fetal toxicity, teratogenicity, developmental harm or clinical safety. The two model outputs are independent and are not averaged. A model score is not necessarily a calibrated probability. SHAP values describe model contributions, not causal mechanisms. The platform is for research screening and experimental prioritization, not a substitute for experimental placental perfusion data or clinical assessment.
