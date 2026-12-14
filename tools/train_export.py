"""Latih Random Forest dari fitur yang IDENTIK dengan browser, lalu ekspor ke model.json.

Input (letakkan di folder yang sama atau beri path):
  X.npy : array (n_sinyal, 6000) sinyal mentah komponen Z, 100 Hz
  y.npy : array (n_sinyal,) label string 'VT' | 'LP' | 'TR' | 'TC'

Pakai:
  pip install numpy scipy scikit-learn
  python tools/train_export.py --X X.npy --y y.npy --out model.json

Mengikuti keputusan EDA di slide: stratified split, class_weight balanced, metrik macro-F1.
Sesuaikan loader data jika dataset kamu berformat lain (mis. .mat atau folder CSV).
"""
import argparse
import json
import os
import sys
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
import features as F

CLASSES = ["VT", "LP", "TR", "TC"]


def export_forest(rf, feature_names, Xtr, ytr):
    trees = []
    for est in rf.estimators_:
        t = est.tree_
        trees.append({
            "left": t.children_left.tolist(),
            "right": t.children_right.tolist(),
            "feature": t.feature.tolist(),
            "threshold": [round(float(v), 6) for v in t.threshold],
            "value": [[round(float(c), 6) for c in row[0]] for row in t.value],
        })
    means, stds = [], []
    for c in rf.classes_:
        sub = Xtr[ytr == c]
        means.append(sub.mean(axis=0).tolist())
        stds.append(sub.std(axis=0).tolist())
    return {
        "classes": [str(c) for c in rf.classes_],
        "feature_names": feature_names,
        "feature_importances": rf.feature_importances_.tolist(),
        "class_means": means,
        "class_stds": stds,
        "trees": trees,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--X", required=True)
    ap.add_argument("--y", required=True)
    ap.add_argument("--out", default="model.json")
    ap.add_argument("--trees", type=int, default=100)
    ap.add_argument("--depth", type=int, default=12)
    a = ap.parse_args()

    X_raw = np.load(a.X)
    y = np.load(a.y).astype(str)
    print("Ekstraksi fitur untuk", len(X_raw), "sinyal ...")
    X = np.vstack([F.signal_to_features(s) for s in X_raw])

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    rf = RandomForestClassifier(n_estimators=a.trees, max_depth=a.depth, min_samples_leaf=2,
                                class_weight="balanced", random_state=42, n_jobs=-1)
    rf.fit(Xtr, ytr)
    pred = rf.predict(Xte)
    print("macro-F1:", round(f1_score(yte, pred, average="macro"), 4))
    print(classification_report(yte, pred, labels=CLASSES, digits=3))
    print("confusion matrix (baris=asli, kolom=prediksi, urutan", CLASSES, ")")
    print(confusion_matrix(yte, pred, labels=CLASSES))

    rf_full = RandomForestClassifier(n_estimators=a.trees, max_depth=a.depth, min_samples_leaf=2,
                                     class_weight="balanced", random_state=42, n_jobs=-1).fit(X, y)
    model = export_forest(rf_full, F.FEATURE_NAMES, X, y)
    model["trained_on"] = {"n": int(len(y)), "holdout_macro_f1": round(float(f1_score(yte, pred, average="macro")), 4)}
    with open(a.out, "w") as f:
        json.dump(model, f, separators=(",", ":"))
    print("Tersimpan:", a.out, round(os.path.getsize(a.out) / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
