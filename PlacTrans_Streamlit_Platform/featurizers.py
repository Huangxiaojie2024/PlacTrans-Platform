# -*- coding: utf-8 -*-
"""PlacTrans molecular feature generation. No retraining or feature selection."""
import math
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, MACCSkeys


def parse_smiles(smiles):
    if smiles is None or not str(smiles).strip():
        raise ValueError("SMILES为空。")
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("RDKit无法解析该SMILES。")
    if len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("检测到多组分SMILES。请提交与训练数据一致的标准化母体结构；平台不会自动去盐或选择片段。")
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    return mol, canonical


def rdkit_features(mol, names):
    registry = dict(Descriptors.descList)
    missing = [x for x in names if x not in registry]
    if missing:
        raise KeyError(f"当前RDKit版本缺少模型描述符：{missing}")
    row = {}
    for name in names:
        value = float(registry[name](mol))
        if not math.isfinite(value):
            raise ValueError(f"描述符{name}计算结果不是有限数值。")
        row[name] = value
    X = pd.DataFrame([row], columns=list(names))
    if X.shape[1] != 75:
        raise ValueError(f"RDKit_GA模型应有75个特征，当前{X.shape[1]}个。")
    return X


def maccs_features(mol, names):
    fp = MACCSkeys.GenMACCSKeys(mol)
    if fp.GetNumBits() != 167:
        raise ValueError(f"MACCS指纹长度异常：{fp.GetNumBits()}，预期167。")
    arr = np.zeros((167,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    full = pd.DataFrame([arr[1:167]], columns=[f"MACCS_{i}" for i in range(1, 167)])
    missing = [x for x in names if x not in full.columns]
    if missing:
        raise KeyError(f"MACCS特征名不正确：{missing}")
    X = full.loc[:, list(names)].astype(np.uint8)
    if X.shape[1] != 70 or not np.isin(X.to_numpy(), [0, 1]).all():
        raise ValueError("MACCS_GA输入必须是70列二元0/1指纹。")
    return X
