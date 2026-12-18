# -*- coding: utf-8 -*-
"""On-demand local SHAP utilities for PlacTrans."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import shap

POS = "#E76F51"
NEG = "#2A9D8F"


def tree_shap_one(model, X, explainer):
    idx = list(model.classes_).index(1)
    try:
        raw = explainer.shap_values(X, check_additivity=False)
    except TypeError:
        raw = explainer.shap_values(X)
    if isinstance(raw, shap.Explanation):
        raw = raw.values
    if isinstance(raw, list):
        arr = np.asarray(raw[idx], dtype=float)
    else:
        arr = np.asarray(raw, dtype=float)
        if arr.ndim == 3:
            if arr.shape[-1] == len(model.classes_):
                arr = arr[0, :, idx]
            elif arr.shape[0] == len(model.classes_):
                arr = arr[idx, 0, :]
            else:
                raise ValueError(f"无法识别Tree SHAP维度：{arr.shape}")
        elif arr.ndim == 2:
            arr = arr[0]
    arr = np.asarray(arr, dtype=float).reshape(-1)
    if len(arr) != X.shape[1]:
        raise ValueError("Tree SHAP特征数与模型输入不一致。")
    expected = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
    base = float(expected[0] if expected.size == 1 else expected[idx])
    return arr, base


def kernel_shap_one(model, X, background, features, nsamples=2188, l1_reg=0.0,
                    progress=None, batch_size=16384):
    from copy import copy
    if list(X.columns) != list(features) or list(background.columns) != list(features):
        raise ValueError("MACCS column order does not match feature_names.json")
    if not np.isin(background.to_numpy(), [0,1]).all() or not np.isin(X.to_numpy(), [0,1]).all():
        raise ValueError("Expected binary MACCS inputs")
    # Keep the cached model unchanged across sessions.
    local = copy(model)
    if hasattr(local, "n_jobs"):
        local.n_jobs = 1
    idx = list(local.classes_).index(1)
    def predict_class1(data):
        data = np.atleast_2d(data)
        n = len(data)
        scores = np.empty(n, dtype=float)
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            frame = pd.DataFrame(data[start:end].astype(np.uint8, copy=False), columns=features)
            scores[start:end] = local.predict_proba(frame)[:, idx]
            if progress is not None and n > len(background):
                progress(end, n)
        return scores
    explainer = shap.KernelExplainer(
        predict_class1,
        background.to_numpy(dtype=np.uint8),
        feature_names=features,
        link="identity"
    )
    raw = explainer.shap_values(
        X.to_numpy(dtype=np.uint8),
        nsamples=int(nsamples),
        l1_reg=float(l1_reg),
        silent=True
    )
    if isinstance(raw, list):
        raw = raw[0]
    arr = np.asarray(raw, dtype=float)
    if arr.ndim == 2:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[0, :, 0]
    arr = arr.reshape(-1)
    if len(arr) != X.shape[1] or not np.isfinite(arr).all():
        raise ValueError("Kernel SHAP特征数与模型输入不一致。")
    base = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    return arr, base


def waterfall_top5(feature_values, shap_values, feature_names,
                   importance, base_value, predicted_probability, title):
    order = importance.sort_values("Mean_abs_SHAP", ascending=False)["Feature"].tolist()
    top = [x for x in order if x in feature_names][:5]
    if len(top) != 5:
        raise ValueError("全局SHAP重要性表中没有完整的Top 5特征。")
    sv = dict(zip(feature_names, np.asarray(shap_values, dtype=float)))
    rows = []
    for f in top:
        v = float(feature_values[f])
        vtxt = str(int(round(v))) if abs(v-round(v)) < 1e-8 else f"{v:.3g}"
        rows.append({"feature": f, "value": vtxt, "shap": float(sv[f])})
    other = [x for x in feature_names if x not in top]
    rows.append({"feature": f"{len(other)} other features", "value": "—",
                 "shap": float(sum(sv[x] for x in other))})
    fx = float(base_value + np.sum(shap_values))
    plot_rows = list(reversed(rows))
    cumulative, segments, xs = float(base_value), [], [float(base_value)]
    for y, r in enumerate(plot_rows):
        x0, x1 = cumulative, cumulative + r["shap"]
        segments.append((y, x0, x1, r["shap"]))
        xs.extend([x0, x1]); cumulative = x1
    fig, ax = plt.subplots(figsize=(5.1, 3.5), dpi=180)
    lo, hi = min(xs+[fx]), max(xs+[fx]); pad = max((hi-lo)*0.2, 0.025)
    ax.set_xlim(lo-pad, hi+pad); span = ax.get_xlim()[1]-ax.get_xlim()[0]
    ax.set_ylim(-1.15, len(rows)+0.65)
    ax.axvline(base_value, color="#888888", linestyle=":", linewidth=.8)
    ax.axvline(fx, color="#444444", linestyle="--", linewidth=.8)
    for y, x0, x1, s in segments:
        if abs(s) < 1e-12: continue
        color = POS if s >= 0 else NEG
        length = abs(x1-x0); tip = min(.5*length, .02*span); h=.28
        if x1 >= x0:
            pts=[(x0,y+h),(x1-tip,y+h),(x1,y),(x1-tip,y-h),(x0,y-h),(x0+tip,y)]
        else:
            pts=[(x0,y+h),(x1+tip,y+h),(x1,y),(x1+tip,y-h),(x0,y-h),(x0-tip,y)]
        ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="black", linewidth=.45))
        ha, tx = ("left", x1+span*.012) if s >= 0 else ("right", x1-span*.012)
        ax.text(tx, y, f"{s:+.3f}", va="center", ha=ha, fontsize=7, color=color, fontweight="bold")
    ax.set_yticks(range(len(plot_rows)))
    ax.set_yticklabels([f"{r['value']} = {r['feature']}" if r['value'] != "—" else r['feature'] for r in plot_rows], fontsize=7)
    ax.text(base_value, -.92, f"E[f(X)] = {base_value:.3f}", ha="center", fontsize=7, color="#555555")
    ax.text(fx, len(rows)+.12, f"SHAP f(x) = {fx:.3f}", ha="center", fontsize=8, fontweight="bold")
    ax.set_xlabel("Contribution to Class 1 output", fontsize=8, fontweight="bold")
    ax.set_title(f"{title}\nModel P(Class 1) = {predicted_probability:.3f}", loc="left", fontsize=8, fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=.35, linewidth=.45); ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    for sp in ["top", "right", "left"]: ax.spines[sp].set_visible(False)
    fig.tight_layout()
    table = pd.DataFrame([{"Feature":r["feature"], "Input value":r["value"], "SHAP contribution":r["shap"]} for r in rows])
    return fig, table, fx
