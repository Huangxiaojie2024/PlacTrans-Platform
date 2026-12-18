# Run in the same Python environment used to train the two final models.
from pathlib import Path
import importlib.metadata, json, platform
packages=['numpy','pandas','scikit-learn','imbalanced-learn','shap','rdkit','joblib','matplotlib']
versions={}
for p in packages:
    try: versions[p]=importlib.metadata.version(p)
    except importlib.metadata.PackageNotFoundError: print('Not installed:',p)
Path('artifacts').mkdir(exist_ok=True)
Path('artifacts/runtime_versions.json').write_text(json.dumps(versions,indent=2),encoding='utf-8')
lines=['streamlit>=1.36,<2']+[f'{p}=={v}' for p,v in versions.items()]
Path('requirements.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
Path('.python-version').write_text('.'.join(platform.python_version().split('.')[:2])+'\n',encoding='utf-8')
print('Generated requirements.txt and runtime_versions.json')
print(json.dumps(versions,indent=2))
